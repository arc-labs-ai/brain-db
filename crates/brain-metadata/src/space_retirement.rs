//! The namespace control store's half of deleting one space generation.
//!
//! A delete claims the active generation (`Active → Retiring`) only when no
//! legal hold names the space, in the same transaction that reads the holds.
//! An unlogged claim is returned to `Active`. Once the generation is erased,
//! its placement row and its pending-work hints are removed together. Every
//! step names one exact generation, so a sibling space and a later generation
//! of the same space are never touched.

use brain_core::{NamespaceId, SpaceId};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use redb::{Database, Durability, WriteTransaction};

use crate::legal_hold::{legal_holds_in_space_in_write, LegalHoldError};
use crate::space_derivation_hint::{derivation_pending_clear, SpaceDerivationHintError};
use crate::space_placement::{
    is_retiring, mark_retiring, remove_exact, revert_retiring, PlacementError, PlacementRemoval,
    SpacePlacement,
};
use crate::space_work_hint::{work_pending_forget_space, SpaceWorkHintError};
use crate::tables::scope::RowScope;

#[derive(Debug, thiserror::Error)]
pub enum SpaceRetirementError {
    #[error("space is under legal hold")]
    LegalHold,
    #[error(transparent)]
    Placement(#[from] PlacementError),
    #[error("space work hint: {0}")]
    WorkHint(#[from] SpaceWorkHintError),
    #[error("space derivation hint: {0}")]
    DerivationHint(#[from] SpaceDerivationHintError),
    #[error(transparent)]
    Hold(#[from] LegalHoldError),
    #[error("space retirement transaction: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("space retirement durability: {0}")]
    Durability(#[from] redb::SetDurabilityError),
    #[error("space retirement commit outcome requires reconciliation: {0}")]
    Commit(#[from] redb::CommitError),
}

/// Claim the active generation `identity` for the delete `request_id`.
/// Any legal hold on the space, space-wide or for one subject, refuses the
/// delete with nothing changed. A repeat of the same request returns its
/// existing claim.
pub fn begin_space_retirement(
    db: &Database,
    identity: SpaceIdentity,
    local_namespace: NamespaceId,
    request_id: [u8; 16],
) -> Result<SpacePlacement, SpaceRetirementError> {
    let txn = immediate(db)?;
    let scope = RowScope::new(local_namespace, identity.space());
    if !legal_holds_in_space_in_write(&txn, scope)?.is_empty() {
        return Err(SpaceRetirementError::LegalHold);
    }
    let retiring = mark_retiring(&txn, identity, request_id)?;
    txn.commit()?;
    Ok(retiring)
}

/// Return the generation claimed by the delete `request_id` to `Active`,
/// for a delete whose record was never logged.
pub fn abort_space_retirement(
    db: &Database,
    identity: SpaceIdentity,
    request_id: [u8; 16],
) -> Result<SpacePlacement, SpaceRetirementError> {
    let txn = immediate(db)?;
    let active = revert_retiring(&txn, identity, request_id)?;
    txn.commit()?;
    Ok(active)
}

/// Remove the erased generation `identity`'s placement row and its space's
/// pending-work hints in one transaction. A missing row or another
/// generation's row changes nothing, so a rerun converges.
pub fn finish_space_retirement(
    db: &Database,
    identity: SpaceIdentity,
) -> Result<PlacementRemoval, SpaceRetirementError> {
    let txn = immediate(db)?;
    let removal = remove_exact(&txn, identity)?;
    if let PlacementRemoval::Removed(_) = removal {
        work_pending_forget_space(&txn, identity.space())?;
        derivation_pending_clear(&txn, identity.space())?;
        txn.commit()?;
    }
    Ok(removal)
}

/// Whether `space` in `namespace` is being deleted, read inside the caller's
/// transaction. A hold must not be placed on a retiring space.
pub fn placement_retiring(
    txn: &WriteTransaction,
    namespace: NamespaceUuid,
    space: SpaceId,
) -> Result<bool, PlacementError> {
    is_retiring(txn, namespace, space)
}

fn immediate(db: &Database) -> Result<WriteTransaction, SpaceRetirementError> {
    let mut txn = db.begin_write()?;
    txn.set_durability(Durability::Immediate)?;
    Ok(txn)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use redb::ReadableDatabase;
    use uuid::Uuid;

    use super::*;
    use crate::legal_hold::{
        legal_hold_set, legal_holds_in_space, HoldScope, LegalHoldRow, LEGAL_HOLDS_TABLE,
    };
    use crate::space_derivation_hint::{derivation_pending_list, derivation_pending_mark};
    use crate::space_placement::{
        CreatePlacement, PlacementState, RecordsEvidence, ReservePlacement, SpacePlacements,
    };
    use crate::space_work_hint::{work_pending_get, work_pending_mark, SpaceWork};
    use crate::tables::entity_mention::SubjectId;

    const NAMESPACE: [u8; 16] = [7; 16];
    const LOCAL: NamespaceId = NamespaceId(11);
    const DELETE: [u8; 16] = [0xD1; 16];

    fn fixture() -> (tempfile::TempDir, Database) {
        let directory = tempfile::tempdir().unwrap();
        let db = Database::create(directory.path().join("control.redb")).unwrap();
        placements(&db).initialize().unwrap();
        (directory, db)
    }

    fn placements(db: &Database) -> SpacePlacements<'_> {
        SpacePlacements::new(db, NamespaceUuid::from_bytes(NAMESPACE), NonZeroU64::MIN).unwrap()
    }

    fn identity(space: u8, generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes(NAMESPACE),
            SpaceId(Uuid::from_bytes([space; 16])),
            Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn activate(db: &Database, identity: SpaceIdentity) -> SpacePlacement {
        let repo = placements(db);
        let intent =
            CreatePlacement::new(identity, [identity.space().0.as_bytes()[0]; 16], [3; 32], 9);
        let ReservePlacement::Reserved(_) = repo.reserve(intent).unwrap() else {
            panic!("space was already placed");
        };
        let evidence = RecordsEvidence::new([5; 16], 1, 42).unwrap();
        repo.attest_initializing(intent, evidence).unwrap();
        let prepared = repo.prepare(intent, evidence).unwrap();
        repo.activate(prepared).unwrap()
    }

    fn mark_hints(db: &Database, space: SpaceId) {
        let txn = db.begin_write().unwrap();
        work_pending_mark(&txn, space, SpaceWork::Links, 5).unwrap();
        derivation_pending_mark(&txn, space, 5).unwrap();
        txn.commit().unwrap();
    }

    fn hints(db: &Database, space: SpaceId) -> (bool, bool) {
        let txn = db.begin_read().unwrap();
        let work = work_pending_get(&txn, space).unwrap().is_some();
        let derivation = derivation_pending_list(&txn, 64)
            .unwrap()
            .iter()
            .any(|(marked, _)| *marked == space);
        (work, derivation)
    }

    fn hold(db: &Database, space: SpaceId, covers: HoldScope) {
        let txn = db.begin_write().unwrap();
        legal_hold_set(
            &txn,
            NamespaceUuid::from_bytes(NAMESPACE),
            RowScope::new(LOCAL, space),
            covers,
            "op",
            "case",
            1,
        )
        .unwrap();
        txn.commit().unwrap();
    }

    fn lookup(db: &Database, space: SpaceId) -> Option<SpacePlacement> {
        placements(db).lookup(space).unwrap()
    }

    #[test]
    fn a_hold_refuses_the_delete_with_nothing_changed() {
        for covers in [
            HoldScope::Space,
            HoldScope::Subject(SubjectId::from_bytes([4; 16])),
        ] {
            let (_directory, db) = fixture();
            let target = identity(1, 1);
            let active = activate(&db, target);
            mark_hints(&db, target.space());
            hold(&db, target.space(), covers);
            assert!(matches!(
                begin_space_retirement(&db, target, LOCAL, DELETE),
                Err(SpaceRetirementError::LegalHold)
            ));
            assert_eq!(lookup(&db, target.space()), Some(active));
            assert_eq!(hints(&db, target.space()), (true, true));
        }
    }

    fn holds(db: &Database, space: SpaceId) -> usize {
        let txn = db.begin_read().unwrap();
        legal_holds_in_space(&txn, RowScope::new(LOCAL, space))
            .unwrap()
            .len()
    }

    #[test]
    fn a_legal_hold_on_a_retiring_space_is_refused_with_nothing_written() {
        for covers in [
            HoldScope::Space,
            HoldScope::Subject(SubjectId::from_bytes([4; 16])),
        ] {
            let (_directory, db) = fixture();
            let target = identity(1, 1);
            activate(&db, target);
            let retiring = begin_space_retirement(&db, target, LOCAL, DELETE).unwrap();
            let txn = db.begin_write().unwrap();
            assert!(matches!(
                legal_hold_set(
                    &txn,
                    target.namespace(),
                    RowScope::new(LOCAL, target.space()),
                    covers,
                    "op",
                    "case",
                    1,
                ),
                Err(LegalHoldError::SpaceRetiring)
            ));
            txn.commit().unwrap();
            assert_eq!(holds(&db, target.space()), 0);
            assert_eq!(lookup(&db, target.space()), Some(retiring));
        }
    }

    #[test]
    fn a_legal_hold_on_an_active_space_is_placed_and_after_an_abort() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        let sibling = identity(2, 1);
        activate(&db, target);
        activate(&db, sibling);
        begin_space_retirement(&db, sibling, LOCAL, DELETE).unwrap();
        hold(&db, target.space(), HoldScope::Space);
        assert_eq!(holds(&db, target.space()), 1);

        abort_space_retirement(&db, sibling, DELETE).unwrap();
        hold(&db, sibling.space(), HoldScope::Space);
        assert_eq!(holds(&db, sibling.space()), 1);
    }

    #[test]
    fn an_unreadable_hold_refuses_the_delete_through_the_shared_lookup() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        let active = activate(&db, target);
        let scope = RowScope::new(LOCAL, target.space());
        let txn = db.begin_write().unwrap();
        txn.open_table(LEGAL_HOLDS_TABLE)
            .unwrap()
            .insert(
                &(scope.namespace_id, scope.space_id_bytes, [2; 17]),
                &LegalHoldRow {
                    set_by: "op".to_owned(),
                    set_at_unix_ms: 1,
                    reason: "case".to_owned(),
                },
            )
            .unwrap();
        txn.commit().unwrap();
        assert!(matches!(
            begin_space_retirement(&db, target, LOCAL, DELETE),
            Err(SpaceRetirementError::Hold(LegalHoldError::Unreadable))
        ));
        assert_eq!(lookup(&db, target.space()), Some(active));
    }

    #[test]
    fn a_hold_on_another_space_or_namespace_does_not_refuse() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        activate(&db, target);
        hold(&db, SpaceId(Uuid::from_bytes([2; 16])), HoldScope::Space);
        let txn = db.begin_write().unwrap();
        legal_hold_set(
            &txn,
            NamespaceUuid::from_bytes(NAMESPACE),
            RowScope::new(NamespaceId(12), target.space()),
            HoldScope::Space,
            "op",
            "case",
            1,
        )
        .unwrap();
        txn.commit().unwrap();
        let retiring = begin_space_retirement(&db, target, LOCAL, DELETE).unwrap();
        assert!(matches!(
            retiring.state(),
            PlacementState::Retiring { request_id, .. } if request_id == DELETE
        ));
    }

    #[test]
    fn begin_marks_retiring_and_a_repeat_returns_the_same_claim() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        let active = activate(&db, target);
        let retiring = begin_space_retirement(&db, target, LOCAL, DELETE).unwrap();
        let PlacementState::Active(evidence) = active.state() else {
            panic!("fixture is not active");
        };
        assert_eq!(
            retiring.state(),
            PlacementState::Retiring {
                evidence,
                request_id: DELETE
            }
        );
        assert_eq!(lookup(&db, target.space()), Some(retiring));
        assert_eq!(
            begin_space_retirement(&db, target, LOCAL, DELETE).unwrap(),
            retiring
        );
        assert!(matches!(
            begin_space_retirement(&db, target, LOCAL, [0xD2; 16]),
            Err(SpaceRetirementError::Placement(
                PlacementError::RetiringElsewhere
            ))
        ));
        let txn = db.begin_write().unwrap();
        assert!(placement_retiring(&txn, target.namespace(), target.space()).unwrap());
        assert!(
            !placement_retiring(&txn, target.namespace(), SpaceId(Uuid::from_bytes([2; 16])))
                .unwrap()
        );
    }

    #[test]
    fn abort_restores_active() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        let active = activate(&db, target);
        begin_space_retirement(&db, target, LOCAL, DELETE).unwrap();
        assert!(matches!(
            abort_space_retirement(&db, target, [0xD2; 16]),
            Err(SpaceRetirementError::Placement(PlacementError::NotRetiring))
        ));
        assert_eq!(abort_space_retirement(&db, target, DELETE).unwrap(), active);
        assert_eq!(lookup(&db, target.space()), Some(active));
        assert_eq!(abort_space_retirement(&db, target, DELETE).unwrap(), active);
        let txn = db.begin_write().unwrap();
        assert!(!placement_retiring(&txn, target.namespace(), target.space()).unwrap());
    }

    #[test]
    fn finish_removes_only_the_generation_and_its_hints_and_is_idempotent() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        let sibling = identity(2, 1);
        activate(&db, target);
        let sibling_active = activate(&db, sibling);
        mark_hints(&db, target.space());
        mark_hints(&db, sibling.space());
        let retiring = begin_space_retirement(&db, target, LOCAL, DELETE).unwrap();

        assert_eq!(
            finish_space_retirement(&db, target).unwrap(),
            PlacementRemoval::Removed(retiring)
        );
        assert_eq!(lookup(&db, target.space()), None);
        assert_eq!(hints(&db, target.space()), (false, false));
        assert_eq!(
            finish_space_retirement(&db, target).unwrap(),
            PlacementRemoval::Absent
        );

        assert_eq!(lookup(&db, sibling.space()), Some(sibling_active));
        assert_eq!(hints(&db, sibling.space()), (true, true));
    }

    #[test]
    fn finish_leaves_another_generation_of_the_space() {
        let (_directory, db) = fixture();
        let retired = identity(1, 1);
        let recreated = identity(1, 2);
        let current = activate(&db, recreated);
        mark_hints(&db, recreated.space());
        assert_eq!(
            finish_space_retirement(&db, retired).unwrap(),
            PlacementRemoval::OtherGeneration(current)
        );
        assert_eq!(lookup(&db, recreated.space()), Some(current));
        assert_eq!(hints(&db, recreated.space()), (true, true));
    }

    #[test]
    fn a_store_without_placements_has_no_retiring_space() {
        let directory = tempfile::tempdir().unwrap();
        let db = Database::create(directory.path().join("control.redb")).unwrap();
        let target = identity(1, 1);
        let txn = db.begin_write().unwrap();
        assert!(!placement_retiring(&txn, target.namespace(), target.space()).unwrap());
    }
}
