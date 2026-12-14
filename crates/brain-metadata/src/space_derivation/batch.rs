//! Several derivations of one space applied as one record.
//!
//! A batch is 1..=[`MAX_DERIVATIONS_PER_RECORD`] derivations of one space
//! identity and namespace with distinct origins. Members apply in order, so
//! each member sees the rows the earlier members wrote. A commit applies every
//! member or none, advances the generation's next LSN once, and records the
//! shared LSN in every member's receipt.

use crate::StatementWriteTransaction;
use brain_core::NamespaceId;
use brain_storage::{wal::Lsn, SpaceIdentity};

use super::{
    advance_next_lsn, apply_space_derivation_member, SpaceDerivation, SpaceDerivationApplied,
    SpaceDerivationError, SpaceDerivationInvalid,
};
use crate::entity::ops::EntityOpError;
use crate::extraction::queue::ExtractionQueueError;
use crate::relation::ops::RelationOpError;
use crate::relation::types::RelationTypeOpError;
use crate::schema::predicate::PredicateOpError;
use crate::statement::StatementOpError;
use crate::tables::edge::EdgeOpError;
use crate::tables::entity_mention::{EntityKeys, MentionStorageError};
use crate::tables::next_lsn::NEXT_LSN_TABLE;
use redb::ReadableTable;

/// The most derivations one record carries.
pub const MAX_DERIVATIONS_PER_RECORD: usize = 16;

/// The placeholder LSN for a standalone graph check.
pub const CHECK_LSN: Lsn = Lsn(1);

/// Checks every member in order inside `db_txn`, each against the rows the
/// earlier members wrote. The caller rolls `db_txn` back.
///
/// A refused member may leave partial rows in `db_txn`, so the results of the
/// members after the first refusal are provisional;
/// [`check_space_derivations_restarting`] settles them. A batch over
/// [`MAX_DERIVATIONS_PER_RECORD`] refuses every member without applying any.
/// A member that names another space identity or namespace than the first
/// member, or repeats an earlier member's origin, is refused without applying.
pub fn check_space_derivations(
    db_txn: &StatementWriteTransaction,
    derivations: &[SpaceDerivation],
    keys: &dyn EntityKeys,
) -> Vec<Result<SpaceDerivationApplied, SpaceDerivationError>> {
    if derivations.len() > MAX_DERIVATIONS_PER_RECORD {
        return derivations.iter().map(|_| Err(too_many().into())).collect();
    }
    let members: Vec<&SpaceDerivation> = derivations.iter().collect();
    check_members(db_txn, &members, keys)
}

/// Applies every member in order, advances the generation's next LSN past
/// `lsn` once, and commits `txn`. Every member's receipt records `lsn`.
///
/// All or nothing: an empty batch, more than [`MAX_DERIVATIONS_PER_RECORD`]
/// members, mixed owners, a repeated origin, or any member's refusal commits
/// nothing. Repeating a committed batch gives `ExactRepeat` for each member.
pub fn commit_space_derivations(
    txn: StatementWriteTransaction,
    derivations: &[SpaceDerivation],
    keys: &dyn EntityKeys,
    lsn: Lsn,
) -> Result<Vec<SpaceDerivationApplied>, SpaceDerivationError> {
    if derivations.is_empty() {
        return Err(SpaceDerivationInvalid::EmptyBatch.into());
    }
    if derivations.len() > MAX_DERIVATIONS_PER_RECORD {
        return Err(too_many().into());
    }
    let mut applied = Vec::with_capacity(derivations.len());
    for (index, derivation) in derivations.iter().enumerate() {
        require_batch_member(&derivations[..index], owner(&derivations[0]), derivation)?;
        applied.push(apply_space_derivation_member(
            &txn,
            derivation,
            keys,
            lsn,
            Some(index as u32),
        )?);
    }
    advance_next_lsn(&txn, lsn)?;
    txn.commit()?;
    Ok(applied)
}

/// The members of a batch that passed one check together, and the members
/// refused, each by its index in the input.
#[derive(Debug)]
pub struct SpaceDerivationBatchCheck {
    accepted: Vec<usize>,
    refused: Vec<(usize, SpaceDerivationError)>,
}

impl SpaceDerivationBatchCheck {
    /// Indices of the members that passed one check together, in input order.
    pub fn accepted(&self) -> &[usize] {
        &self.accepted
    }

    /// Indices of the refused members with their refusals, in input order.
    pub fn refused(&self) -> &[(usize, SpaceDerivationError)] {
        &self.refused
    }

    pub fn into_parts(self) -> (Vec<usize>, Vec<(usize, SpaceDerivationError)>) {
        (self.accepted, self.refused)
    }
}

/// Checks the batch in a fresh transaction from `begin`, drops the first
/// refused member and checks the rest again, until one check passes every
/// remaining member. Each transaction is rolled back. Every restart drops one
/// member, so a batch restarts at most [`MAX_DERIVATIONS_PER_RECORD`] times.
///
/// A store fault ends the check with that fault instead of refusing the
/// member it surfaced in. A batch over [`MAX_DERIVATIONS_PER_RECORD`] is
/// refused whole.
pub fn check_space_derivations_restarting<E>(
    mut begin: impl FnMut() -> Result<StatementWriteTransaction, E>,
    derivations: &[SpaceDerivation],
    keys: &dyn EntityKeys,
) -> Result<SpaceDerivationBatchCheck, E>
where
    E: From<SpaceDerivationError>,
{
    if derivations.len() > MAX_DERIVATIONS_PER_RECORD {
        return Err(SpaceDerivationError::from(too_many()).into());
    }
    let mut remaining: Vec<usize> = (0..derivations.len()).collect();
    let mut refused = Vec::new();
    loop {
        let members: Vec<&SpaceDerivation> = remaining.iter().map(|&i| &derivations[i]).collect();
        let txn = begin()?;
        let first_refusal = check_members(&txn, &members, keys)
            .into_iter()
            .enumerate()
            .find_map(|(position, result)| result.err().map(|error| (position, error)));
        drop(txn);
        let Some((position, error)) = first_refusal else {
            return Ok(SpaceDerivationBatchCheck {
                accepted: remaining,
                refused,
            });
        };
        if is_store_fault(&error) {
            return Err(error.into());
        }
        refused.push((remaining.remove(position), error));
    }
}

fn check_members(
    db_txn: &StatementWriteTransaction,
    members: &[&SpaceDerivation],
    keys: &dyn EntityKeys,
) -> Vec<Result<SpaceDerivationApplied, SpaceDerivationError>> {
    let Some(first) = members.first() else {
        return Vec::new();
    };
    let batch = owner(first);
    let mut check_lsn = None;
    members
        .iter()
        .enumerate()
        .map(|(index, derivation)| {
            let earlier = members[..index].iter().copied();
            require_batch_member(earlier, batch, derivation)?;
            let lsn = match check_lsn {
                Some(lsn) => lsn,
                None => *check_lsn.insert(next_check_lsn(db_txn)?),
            };
            apply_space_derivation_member(db_txn, derivation, keys, lsn, Some(index as u32))
        })
        .collect()
}

/// Speculative settlement transitions use the generation's next operation LSN.
fn next_check_lsn(txn: &StatementWriteTransaction) -> Result<Lsn, SpaceDerivationError> {
    let table = txn.open_table(NEXT_LSN_TABLE)?;
    let next = table.get(())?.map_or(1, |row| row.value().max(1));
    Ok(Lsn(next))
}

/// The space identity and namespace every member of a batch shares.
type BatchOwner = (SpaceIdentity, NamespaceId);

fn owner(derivation: &SpaceDerivation) -> BatchOwner {
    (derivation.identity(), derivation.namespace())
}

fn require_batch_member<'a>(
    earlier: impl IntoIterator<Item = &'a SpaceDerivation>,
    batch: BatchOwner,
    derivation: &SpaceDerivation,
) -> Result<(), SpaceDerivationInvalid> {
    if owner(derivation) != batch {
        return Err(SpaceDerivationInvalid::MixedOwners);
    }
    let key = derivation.origin.key();
    if earlier.into_iter().any(|e| e.origin.key() == key) {
        return Err(SpaceDerivationInvalid::DuplicateOrigin);
    }
    Ok(())
}

fn too_many() -> SpaceDerivationInvalid {
    SpaceDerivationInvalid::TooMany {
        what: "derivations in one record",
        limit: MAX_DERIVATIONS_PER_RECORD,
    }
}

/// A failure of the store itself rather than of the member it surfaced in.
fn is_store_fault(error: &SpaceDerivationError) -> bool {
    matches!(
        error,
        SpaceDerivationError::Table(_)
            | SpaceDerivationError::Storage(_)
            | SpaceDerivationError::Commit(_)
            | SpaceDerivationError::Queue(
                ExtractionQueueError::Storage(_) | ExtractionQueueError::Table(_)
            )
            | SpaceDerivationError::Entity(EntityOpError::Storage(_) | EntityOpError::Table(_))
            | SpaceDerivationError::Entity(EntityOpError::MentionStorage(
                MentionStorageError::Storage(_) | MentionStorageError::Table(_)
            ))
            | SpaceDerivationError::Statement(
                StatementOpError::Storage(_) | StatementOpError::Table(_)
            )
            | SpaceDerivationError::Relation(
                RelationOpError::Storage(_) | RelationOpError::Table(_)
            )
            | SpaceDerivationError::Predicate(
                PredicateOpError::Storage(_) | PredicateOpError::Table(_)
            )
            | SpaceDerivationError::RelationType(
                RelationTypeOpError::Storage(_) | RelationTypeOpError::Table(_)
            )
            | SpaceDerivationError::Edge(EdgeOpError::Storage(_) | EdgeOpError::Table(_))
    )
}
