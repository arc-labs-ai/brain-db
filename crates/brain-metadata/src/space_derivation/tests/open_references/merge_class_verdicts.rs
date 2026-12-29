//! Review's verdict that two entities are distinct holds between their
//! merge classes: whatever is merged into either side by hand, no automatic
//! path reunites the pair, and an unmerge returns each entity to exactly the
//! verdicts its own class carries. A pending review proposal keeps its open
//! entity for review, and a dismissed proposal is told apart from a
//! reviewer's rejection.

use super::*;
use crate::entity::distinct::ENTITY_DISTINCT_TABLE;
use crate::entity::merge::{
    confirmed_name_holders, EntityMergeOpError, MergeAuthority, NameHolders,
};
use crate::tables::merge_review_queue::proposal_status;
use brain_core::nodes::entity::AliasEvidence;

/// Two more names of `domain`'s entity type, for a third and a fourth
/// entity.
fn more_names(domain: &Domain) -> (&'static str, &'static str) {
    match domain.entity_type {
        "Person" => ("Lena Okafor", "Tomas Reyes"),
        "Concept" => ("gen-d6", "gen-e8"),
        _ => ("Birch Vale LLP", "Corran Hale LLP"),
    }
}

/// Attempts an automatic merge of `merged` into `survivor`, committing it
/// only when it succeeds.
fn automatic_merge(
    db: &crate::MetadataDb,
    survivor: EntityId,
    merged: EntityId,
) -> Result<(), EntityMergeOpError> {
    let txn = db.statement_write_txn().unwrap();
    let merged = merge_entity(
        &txn,
        survivor,
        merged,
        1.0,
        "automatic".into(),
        MergeActor::System,
        MergeAuthority::Automatic,
        60,
        AT + 50,
    );
    match merged {
        Ok(_) => txn.commit().unwrap(),
        Err(_) => txn.abort().unwrap(),
    }
    merged.map(|_| ())
}

/// Asserts an automatic merge of `merged` into `survivor` is refused as
/// judged distinct and changes nothing.
fn assert_automatic_merge_refused(
    db: &crate::MetadataDb,
    survivor: EntityId,
    merged: EntityId,
    words: &str,
) {
    let refused = automatic_merge(db, survivor, merged);
    assert!(
        matches!(refused, Err(EntityMergeOpError::JudgedDistinct { .. })),
        "{words}: {survivor:?} <- {merged:?}: {refused:?}"
    );
    assert_eq!(row(db, merged).merged_into(), None, "{words}");
}

/// Whether a reference proposal of `source` with `candidate` would be
/// parked now. Writes nothing.
fn would_park(db: &crate::MetadataDb, source: EntityId, candidate: EntityId) -> bool {
    let txn = db.write_txn().unwrap();
    let parked = crate::entity::duplicates::park_reference_proposal(
        &txn,
        scope(),
        source,
        candidate,
        AT + 40,
    )
    .unwrap();
    txn.abort().unwrap();
    parked
}

/// The status of the review proposal `proposal`.
fn status_of(db: &crate::MetadataDb, proposal: brain_core::MergeId) -> u8 {
    let read = db.read_txn().unwrap();
    let queue = read.open_table(MERGE_REVIEW_QUEUE_TABLE).unwrap();
    let scope = scope();
    let found = queue
        .get(&(
            scope.namespace_id,
            scope.space_id_bytes,
            proposal.to_bytes(),
        ))
        .unwrap()
        .unwrap()
        .value();
    found.status
}

/// Every verdict row of the space, as `(entity, other)`, sorted.
fn verdict_rows(db: &crate::MetadataDb) -> Vec<(EntityId, EntityId)> {
    let read = db.read_txn().unwrap();
    let table = read.open_table(ENTITY_DISTINCT_TABLE).unwrap();
    let mut rows: Vec<_> = table
        .iter()
        .unwrap()
        .map(|entry| {
            let key = entry.unwrap().0.value();
            (EntityId::from_bytes(key.2), EntityId::from_bytes(key.3))
        })
        .collect();
    rows.sort_unstable();
    rows
}

/// Records review's verdict that `a` and `b` are distinct.
fn judge(db: &crate::MetadataDb, a: EntityId, b: EntityId) {
    let txn = db.write_txn().unwrap();
    crate::entity::distinct::judge_distinct(&txn, scope(), a, b).unwrap();
    txn.commit().unwrap();
}

/// Both rows of the pair `(a, b)`, sorted, for comparing with
/// [`verdict_rows`].
fn both_ways(pairs: &[(EntityId, EntityId)]) -> Vec<(EntityId, EntityId)> {
    let mut rows: Vec<_> = pairs.iter().flat_map(|&(a, b)| [(a, b), (b, a)]).collect();
    rows.sort_unstable();
    rows
}

#[test]
fn a_verdict_holds_after_review_merges_the_holder_into_a_third_entity() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        let third = put_entity(&db, domain.entity_type, more_names(&domain).0);
        merge_by_hand(&db, third, holder);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: the holder's merge never late-merges the open entity into {third:?}",
            domain.words
        );
        assert_eq!(
            row(&db, open).standing(),
            EntityStanding::Open,
            "{}",
            domain.words
        );
        assert_eq!(
            counts(&db),
            (1, 0),
            "{}: still open, not ambiguous",
            domain.words
        );
        assert!(
            judged_distinct(&db, open, third),
            "{}: holds for the class",
            domain.words
        );
        assert!(
            judged_distinct(&db, third, open),
            "{}: either way",
            domain.words
        );

        let outcome = settle(&db, &[description_key(domain.description)]);
        assert_eq!(
            outcome,
            LateResolutions {
                rows_read: outcome.rows_read,
                ..LateResolutions::default()
            },
            "{}",
            domain.words
        );
        assert_eq!(row(&db, open).merged_into(), None, "{}", domain.words);
        assert!(
            !would_park(&db, open, third),
            "{}: never proposed",
            domain.words
        );
        assert!(
            !would_park(&db, third, open),
            "{}: either way",
            domain.words
        );
        assert_automatic_merge_refused(&db, third, open, domain.words);
        assert!(reference_proposals(&db).is_empty(), "{}", domain.words);
        assert_eq!(counts(&db), (1, 0), "{}", domain.words);
    }
}

#[test]
fn a_verdict_holds_after_review_merges_the_open_entity_into_another() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        let other = put_entity(&db, domain.entity_type, more_names(&domain).0);
        merge_by_hand(&db, other, open);
        assert_eq!(
            row(&db, open).merged_into(),
            Some(other),
            "{}",
            domain.words
        );
        assert!(
            judged_distinct(&db, other, holder),
            "{}: holds for the class",
            domain.words
        );
        assert!(
            !would_park(&db, other, holder),
            "{}: never proposed",
            domain.words
        );
        assert!(
            !would_park(&db, holder, other),
            "{}: either way",
            domain.words
        );
        assert_automatic_merge_refused(&db, holder, other, domain.words);
        assert_automatic_merge_refused(&db, other, holder, domain.words);
        assert_eq!(row(&db, holder).merged_into(), None, "{}", domain.words);
    }
}

/// Three entities `(a, b, c)` of `domain` merged as the chain a → b → c by
/// hand and unmerged end first, so review judged each pair distinct.
fn chain_judged_distinct(
    db: &crate::MetadataDb,
    domain: &Domain,
) -> (EntityId, EntityId, EntityId) {
    let a = put_entity(db, domain.entity_type, domain.name);
    let b = put_entity(db, domain.entity_type, domain.other);
    let c = put_entity(db, domain.entity_type, more_names(domain).0);
    merge_by_hand(db, b, a);
    merge_by_hand(db, c, b);
    unmerge_by_hand(db, a);
    unmerge_by_hand(db, b);
    for (x, y) in [(a, b), (a, c), (b, c)] {
        assert!(judged_distinct(db, x, y), "{}: {x:?} / {y:?}", domain.words);
    }
    (a, b, c)
}

#[test]
fn chain_verdicts_survive_a_merge_of_each_member_into_a_fourth_entity() {
    for domain in DOMAINS {
        for joined in 0..3 {
            let (_dir, db, _) = fixture();
            let (a, b, c) = chain_judged_distinct(&db, &domain);
            let members = [a, b, c];
            let fourth = put_entity(&db, domain.entity_type, more_names(&domain).1);
            merge_by_hand(&db, fourth, members[joined]);
            for (index, &other) in members.iter().enumerate() {
                if index == joined {
                    assert!(
                        !judged_distinct(&db, fourth, other),
                        "{}: one class",
                        domain.words
                    );
                    continue;
                }
                assert!(
                    judged_distinct(&db, fourth, other),
                    "{}: {:?} joined {fourth:?}, still distinct from {other:?}",
                    domain.words,
                    members[joined]
                );
                assert!(
                    judged_distinct(&db, members[joined], other),
                    "{}",
                    domain.words
                );
                assert_automatic_merge_refused(&db, fourth, other, domain.words);
                assert_automatic_merge_refused(&db, other, fourth, domain.words);
            }
            let rest: Vec<_> = (0..3).filter(|&index| index != joined).collect();
            assert!(
                judged_distinct(&db, members[rest[0]], members[rest[1]]),
                "{}: the other pair is untouched",
                domain.words
            );
        }
    }
}

#[test]
fn unmerging_the_holder_from_the_third_entity_restores_exactly_the_former_verdicts() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        let third = put_entity(&db, domain.entity_type, more_names(&domain).0);
        assert!(
            !judged_distinct(&db, open, third),
            "{}: before",
            domain.words
        );
        let rows_before = verdict_rows(&db);
        merge_by_hand(&db, third, holder);
        assert!(
            judged_distinct(&db, open, third),
            "{}: merged",
            domain.words
        );
        assert_eq!(
            verdict_rows(&db),
            rows_before,
            "{}: no row moved",
            domain.words
        );
        unmerge_by_hand(&db, holder);
        assert!(
            !judged_distinct(&db, open, third),
            "{}: restored",
            domain.words
        );
        assert!(judged_distinct(&db, open, holder), "{}: kept", domain.words);
        assert!(
            judged_distinct(&db, holder, third),
            "{}: the unmerge's own verdict",
            domain.words
        );
        assert!(
            would_park(&db, open, third),
            "{}: eligible again",
            domain.words
        );
        assert_automatic_merge_refused(&db, holder, open, domain.words);
        automatic_merge(&db, third, open)
            .unwrap_or_else(|error| panic!("{}: eligible again: {error:?}", domain.words));
        assert_eq!(
            row(&db, open).merged_into(),
            Some(third),
            "{}",
            domain.words
        );
    }
}

#[test]
fn unmerging_the_open_entity_from_another_restores_exactly_the_former_verdicts() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        let other = put_entity(&db, domain.entity_type, more_names(&domain).0);
        merge_by_hand(&db, other, open);
        assert!(
            judged_distinct(&db, other, holder),
            "{}: merged",
            domain.words
        );
        unmerge_by_hand(&db, open);
        assert!(
            !judged_distinct(&db, other, holder),
            "{}: restored",
            domain.words
        );
        assert!(judged_distinct(&db, open, holder), "{}: kept", domain.words);
        assert!(
            judged_distinct(&db, open, other),
            "{}: the unmerge's own verdict",
            domain.words
        );
        assert!(
            would_park(&db, other, holder),
            "{}: eligible again",
            domain.words
        );
    }
}

#[test]
fn a_reviewer_merge_across_classes_clears_only_the_rows_linking_them() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (third, fourth) = more_names(&domain);
        let root = put_entity(&db, domain.entity_type, domain.name);
        let member = put_entity(&db, domain.entity_type, domain.other);
        let joined = put_entity(&db, domain.entity_type, third);
        let outsider = put_entity(&db, domain.entity_type, fourth);
        merge_by_hand(&db, root, member);
        judge(&db, member, joined);
        judge(&db, root, outsider);
        assert!(
            judged_distinct(&db, root, joined),
            "{}: through its member",
            domain.words
        );
        assert_automatic_merge_refused(&db, root, joined, domain.words);

        merge_by_hand(&db, root, joined);
        assert_eq!(
            row(&db, joined).merged_into(),
            Some(root),
            "{}",
            domain.words
        );
        assert_eq!(
            verdict_rows(&db),
            both_ways(&[(root, outsider)]),
            "{}: only the linking pair was cleared",
            domain.words
        );
        assert!(
            judged_distinct(&db, joined, outsider),
            "{}: the class's verdict",
            domain.words
        );

        // A verdict naming neither class is untouched by their merge.
        let (_dir, db, _) = fixture();
        let left = put_entity(&db, domain.entity_type, domain.name);
        let right = put_entity(&db, domain.entity_type, domain.other);
        let elsewhere = put_entity(&db, domain.entity_type, third);
        let apart = put_entity(&db, domain.entity_type, fourth);
        judge(&db, left, right);
        judge(&db, elsewhere, apart);
        merge_by_hand(&db, left, right);
        assert_eq!(
            verdict_rows(&db),
            both_ways(&[(elsewhere, apart)]),
            "{}",
            domain.words
        );
    }
}

#[test]
fn a_pending_proposal_keeps_its_open_entity_for_review_across_restore_and_arrival() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let open = publish_described(&db, &domain, memory(1));
        reject(&db, reference_proposal_id(open, first), AT + 5);
        let pending = vec![reference_proposal_id(open, second)];
        assert_eq!(
            pending_reference_proposals(&db),
            pending,
            "{}",
            domain.words
        );
        assert_eq!(counts(&db), (1, 1), "{}", domain.words);

        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        assert_eq!(counts(&db), (0, 0), "{}: discarded", domain.words);
        assert_eq!(
            pending_reference_proposals(&db),
            pending,
            "{}: kept",
            domain.words
        );
        restore(&db, memory(1), AT + 20);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: the restore merges it into no holder",
            domain.words
        );
        assert_eq!(
            counts(&db),
            (1, 1),
            "{}: open and ambiguous again",
            domain.words
        );
        assert_eq!(
            pending_reference_proposals(&db),
            pending,
            "{}",
            domain.words
        );

        let outcome = settle(&db, &[description_key(domain.description)]);
        assert!(outcome.merged.is_empty(), "{}: {outcome:?}", domain.words);
        assert_eq!(row(&db, open).merged_into(), None, "{}", domain.words);
        assert_eq!(counts(&db), (1, 1), "{}", domain.words);
        assert_eq!(
            pending_reference_proposals(&db),
            pending,
            "{}",
            domain.words
        );
    }
}

#[test]
fn a_pending_proposal_keeps_its_open_entity_for_review_when_its_holders_merge() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let open = publish_described(&db, &domain, memory(1));
        assert_eq!(counts(&db), (1, 1), "{}", domain.words);
        merge_by_hand(&db, second, first);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: one holder is left, but review decides",
            domain.words
        );
        assert_eq!(counts(&db), (1, 1), "{}: still ambiguous", domain.words);
        assert!(
            pending_reference_proposals(&db).contains(&reference_proposal_id(open, second)),
            "{}",
            domain.words
        );
    }
}

#[test]
fn a_merged_or_tombstoned_holder_is_not_a_holder() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let kept = put_entity(&db, domain.entity_type, domain.name);
        let merged = put_entity(&db, domain.entity_type, domain.other);
        merge_by_hand(&db, kept, merged);
        let holders = |db: &crate::MetadataDb, name: &str| {
            let txn = db.write_txn().unwrap();
            let found = confirmed_name_holders(&txn, scope(), name_key(name)).unwrap();
            txn.abort().unwrap();
            found
        };
        assert_eq!(
            holders(&db, domain.other),
            NameHolders::Holders(vec![kept]),
            "{}: the merged entity's name is held by its survivor alone",
            domain.words
        );
        let txn = db.write_txn().unwrap();
        crate::entity::ops::entity_tombstone(&txn, &keys(), kept).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            holders(&db, domain.name),
            NameHolders::Holders(Vec::new()),
            "{}",
            domain.words
        );
        assert_eq!(
            holders(&db, domain.other),
            NameHolders::Holders(Vec::new()),
            "{}",
            domain.words
        );

        // An open entity whose description a tombstoned entity held
        // resolves into the one live holder.
        let (_dir, db, _) = fixture();
        let open = publish_described(&db, &domain, memory(1));
        let gone = put_entity(&db, domain.entity_type, domain.name);
        let live = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, gone, domain.description);
        describe(&db, live, domain.description);
        let txn = db.write_txn().unwrap();
        crate::entity::ops::entity_tombstone(&txn, &keys(), gone).unwrap();
        txn.commit().unwrap();
        let outcome = settle(&db, &[description_key(domain.description)]);
        assert_eq!(outcome.merged, vec![(open, live)], "{}", domain.words);
        assert_eq!(counts(&db), (0, 0), "{}: resolved", domain.words);
        assert!(
            reference_proposals(&db).is_empty(),
            "{}: never reviewed",
            domain.words
        );
    }
}

#[test]
fn a_dismissed_proposal_is_told_apart_from_a_reviewer_rejection() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        // Resolved by hand: the remaining proposal is dismissed.
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let open = publish_described(&db, &domain, memory(1));
        let (rejected, dismissed) = (
            reference_proposal_id(open, first),
            reference_proposal_id(open, second),
        );
        reject(&db, rejected, AT + 5);
        merge_by_hand(&db, second, open);
        assert_eq!(
            status_of(&db, rejected),
            proposal_status::REJECTED,
            "{}",
            domain.words
        );
        assert_eq!(
            status_of(&db, dismissed),
            proposal_status::DISMISSED,
            "{}",
            domain.words
        );
        assert_eq!(counts(&db), (0, 0), "{}", domain.words);
        assert!(
            judged_distinct(&db, second, first),
            "{}: the rejection holds for the class it joined",
            domain.words
        );

        // Forgotten for good: every pending proposal is dismissed and no
        // verdict is recorded.
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let open = publish_described(&db, &domain, memory(1));
        forget_for_good(
            &db,
            memory(1),
            SpaceForgetTransition::HardFromActive,
            AT + 10,
        );
        for candidate in [first, second] {
            let proposal = reference_proposal_id(open, candidate);
            assert_eq!(
                status_of(&db, proposal),
                proposal_status::DISMISSED,
                "{}",
                domain.words
            );
            assert!(
                !judged_distinct(&db, open, candidate),
                "{}: no verdict",
                domain.words
            );
        }
        assert!(
            pending_reference_proposals(&db).is_empty(),
            "{}",
            domain.words
        );
    }
}

/// Records `spelling` as a confirmed alias of `entity`.
fn confirm_alias(db: &crate::MetadataDb, entity: EntityId, spelling: &str) {
    let txn = db.write_txn().unwrap();
    crate::entity::ops::entity_record_resolved_alias(
        &txn,
        &keys(),
        entity,
        AliasEvidence::Confirmed,
        &MentionWrite::named(SUBJECT, SessionId(4), memory(1), AT + 6, spelling),
        MentionOrder::Arrival,
    )
    .unwrap();
    txn.commit().unwrap();
}

/// The candidates `entity` is proposed to duplicate.
fn duplicate_candidates(db: &crate::MetadataDb, entity: EntityId) -> Vec<EntityId> {
    crate::entity::duplicates::merge_proposals_of(&db.read_txn().unwrap(), entity)
        .unwrap()
        .into_iter()
        .map(|proposal| proposal.candidate)
        .collect()
}

#[test]
fn a_resolved_alias_proposes_no_duplicate_review_judged_distinct() {
    for domain in DOMAINS {
        // No verdict: the colliding holder is proposed.
        let (_dir, db, _) = fixture();
        let named = put_entity(&db, domain.entity_type, domain.name);
        let aliased = put_entity(&db, domain.entity_type, domain.other);
        confirm_alias(&db, aliased, domain.name);
        assert_eq!(
            duplicate_candidates(&db, aliased),
            vec![named],
            "{}",
            domain.words
        );

        // The pair judged distinct: nothing is proposed.
        let (_dir, db, _) = fixture();
        let named = put_entity(&db, domain.entity_type, domain.name);
        let aliased = put_entity(&db, domain.entity_type, domain.other);
        judge(&db, named, aliased);
        confirm_alias(&db, aliased, domain.name);
        assert!(
            duplicate_candidates(&db, aliased).is_empty(),
            "{}",
            domain.words
        );

        // Judged distinct from an entity merged into the alias's holder.
        let (_dir, db, _) = fixture();
        let named = put_entity(&db, domain.entity_type, domain.name);
        let aliased = put_entity(&db, domain.entity_type, domain.other);
        let absorbed = put_entity(&db, domain.entity_type, more_names(&domain).0);
        judge(&db, named, absorbed);
        merge_by_hand(&db, aliased, absorbed);
        confirm_alias(&db, aliased, domain.name);
        assert!(
            duplicate_candidates(&db, aliased).is_empty(),
            "{}: the verdict holds for the class",
            domain.words
        );
    }
}
