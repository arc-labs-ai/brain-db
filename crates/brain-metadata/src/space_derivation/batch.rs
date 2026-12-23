//! Several derivations of one space applied as one record.
//!
//! A batch is 1..=[`MAX_DERIVATIONS_PER_RECORD`] derivations of one space
//! identity and namespace with distinct origins. Members apply in order, so
//! each member sees the rows the earlier members wrote. A commit applies every
//! member or none, advances the generation's next LSN once, and records the
//! shared LSN in every member's receipt.

use std::borrow::Cow;

use brain_core::derivation_timing::{commit_stage, without_commit_stages, CommitStage};
use brain_core::NamespaceId;
use brain_storage::{
    wal::{
        payload::{SpaceDerivationBody, SpaceDerivationOrigin, SpaceDerivationPayload},
        Lsn,
    },
    SpaceIdentity,
};

use crate::{StatementWriteTransaction, WriteKey};

use super::{
    advance_next_lsn, apply_space_derivation_member, open_source_text, source_str,
    DerivationHistory, DerivationOrigin, DerivationSeal, SpaceDerivation, SpaceDerivationApplied,
    SpaceDerivationError, SpaceDerivationInvalid,
};
use crate::entity::ops::EntityOpError;
use crate::extraction::queue::ExtractionQueueError;
use crate::relation::ops::RelationOpError;
use crate::relation::types::RelationTypeOpError;
use crate::schema::predicate::PredicateOpError;
use crate::statement::StatementOpError;
use crate::tables::edge::EdgeOpError;
use crate::tables::entity_mention::{
    EntityKeys, MentionKeyError, MentionStorageError, SubjectId, SubjectKeyState,
};
use crate::tables::next_lsn::NEXT_LSN_TABLE;
use redb::ReadableTable;

/// The most derivations one record carries.
pub const MAX_DERIVATIONS_PER_RECORD: usize = 16;

// Graph transitions use a range disjoint from the raw WAL member index.
pub fn graph_progress_key(lsn: Lsn, member: u32) -> WriteKey {
    WriteKey::new(
        lsn.raw(),
        2 * MAX_DERIVATIONS_PER_RECORD as u32 + member * 8,
    )
}

/// The placeholder LSN for a standalone graph check.
pub const CHECK_LSN: Lsn = Lsn(1);

/// Checks every member in order inside `db_txn`, each against the rows the
/// earlier members wrote. The caller rolls `db_txn` back.
///
/// A refused member may leave partial rows in `db_txn`, so the results of the
/// members after the first refusal are provisional;
/// [`prepare_space_derivations_restarting`] settles them. A batch over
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

/// A live graph batch or a WAL record of derivations.
pub enum SpaceDerivationBatch<'a> {
    Graphs(&'a [SpaceDerivation]),
    Record(&'a SpaceDerivationPayload),
}

impl<'a> From<&'a [SpaceDerivation]> for SpaceDerivationBatch<'a> {
    fn from(derivations: &'a [SpaceDerivation]) -> Self {
        Self::Graphs(derivations)
    }
}

impl<'a, const N: usize> From<&'a [SpaceDerivation; N]> for SpaceDerivationBatch<'a> {
    fn from(derivations: &'a [SpaceDerivation; N]) -> Self {
        Self::Graphs(derivations)
    }
}

impl<'a> From<&'a SpaceDerivationPayload> for SpaceDerivationBatch<'a> {
    fn from(record: &'a SpaceDerivationPayload) -> Self {
        Self::Record(record)
    }
}

/// A member's origin identity within its batch.
type BatchOrigin = [u8; 17];

/// Applies every member in order, advances the next LSN, and commits atomically.
/// The returned graph outcomes omit erased-subject entries.
/// An empty, oversized, mixed-owner or repeated-origin batch commits nothing.
/// A record with only erased-subject entries leaves the next LSN untouched.
pub fn commit_space_derivations<'a>(
    txn: StatementWriteTransaction,
    batch: impl Into<SpaceDerivationBatch<'a>>,
    keys: &dyn EntityKeys,
    lsn: Lsn,
) -> Result<Vec<SpaceDerivationApplied>, SpaceDerivationError> {
    let batch = batch.into();
    let (count, batch_owner) = match batch {
        SpaceDerivationBatch::Graphs(graphs) => (
            graphs.len(),
            owner(graphs.first().ok_or(SpaceDerivationInvalid::EmptyBatch)?),
        ),
        SpaceDerivationBatch::Record(record) => (
            record.entries().len(),
            (record.identity(), record.local_namespace()),
        ),
    };
    if count > MAX_DERIVATIONS_PER_RECORD {
        return Err(too_many().into());
    }
    if lsn.raw() == 0 {
        return Err(SpaceDerivationError::MissingLsn);
    }
    let mut seen = [None; MAX_DERIVATIONS_PER_RECORD];
    let mut applied = Vec::new();
    let mut history = DerivationHistory::default();
    let mut record_time = 0;
    let mut erased = 0;
    for index in 0..count {
        let graph = match batch {
            SpaceDerivationBatch::Graphs(graphs) => {
                let graph = &graphs[index];
                register_member(
                    &mut seen,
                    index,
                    batch_owner,
                    owner(graph),
                    graph.origin.key(),
                )?;
                Cow::Borrowed(graph)
            }
            SpaceDerivationBatch::Record(record) => {
                let entry = &record.entries()[index];
                let origin = match entry.origin() {
                    SpaceDerivationOrigin::Extraction { memory_id } => {
                        DerivationOrigin::Extraction { memory_id }
                    }
                    SpaceDerivationOrigin::Request {
                        request_id,
                        request_hash,
                    } => DerivationOrigin::Request {
                        request_id,
                        request_digest: request_hash,
                    },
                };
                register_member(&mut seen, index, batch_owner, batch_owner, origin.key())?;
                let subject = entry.subject().map(SubjectId::from_bytes);
                // An assertion set cites its source text, read from the
                // memory it was derived from.
                let text = match (origin, entry.body()) {
                    (
                        DerivationOrigin::Extraction { memory_id },
                        SpaceDerivationBody::AssertionSet(_),
                    ) => open_source_text(&txn, keys, memory_id)?,
                    _ => None,
                };
                let source_text = text.as_deref().map(|bytes| source_str(bytes)).transpose()?;
                match SpaceDerivation::open(
                    record.identity(),
                    record.local_namespace(),
                    origin,
                    subject,
                    record.derived_at_unix_nanos(),
                    DerivationSeal {
                        bytes: entry.body().as_bytes(),
                        source_text,
                    },
                    keys,
                ) {
                    Ok(graph) => Cow::Owned(graph),
                    Err(SpaceDerivationError::Seal(MentionKeyError::NoSubjectKey))
                        if subject.is_some_and(|id| {
                            keys.subject_key_state(id) == SubjectKeyState::Erased
                        }) =>
                    {
                        erased += 1;
                        continue;
                    }
                    Err(error) => return Err(error),
                }
            }
        };
        let (outcome, events) = commit_stage(CommitStage::MemberApply, || {
            apply_space_derivation_member(&txn, &graph, keys, lsn, Some(applied.len() as u32))
        })?;
        history.extend(events);
        record_time = record_time.max(graph.derived_at_unix_nanos);
        applied.push(outcome);
    }
    if erased != count {
        commit_stage(
            CommitStage::History,
            || -> Result<(), SpaceDerivationError> {
                history.append(&txn, record_time, lsn)?;
                advance_next_lsn(&txn, lsn)?;
                Ok(())
            },
        )?;
        commit_stage(CommitStage::RedbCommit, || txn.commit())?;
    }
    Ok(applied)
}

fn register_member(
    seen: &mut [Option<BatchOrigin>],
    index: usize,
    batch: BatchOwner,
    member: BatchOwner,
    origin: BatchOrigin,
) -> Result<(), SpaceDerivationInvalid> {
    require_batch_member(batch, member, seen[..index].contains(&Some(origin)))?;
    seen[index] = Some(origin);
    Ok(())
}

/// The members of a batch prepared and checked together: each accepted
/// member's derivation by its index in the input, in input order, and each
/// refused member's refusal by its index.
#[derive(Debug)]
pub struct PreparedSpaceDerivations {
    accepted: ByIndex<SpaceDerivation>,
    refused: ByIndex<SpaceDerivationError>,
}

/// Values each paired with its member's index in the batch input.
type ByIndex<T> = Vec<(usize, T)>;

impl PreparedSpaceDerivations {
    /// Indices of the members that passed one check together, in input order.
    pub fn accepted(&self) -> impl Iterator<Item = usize> + '_ {
        self.accepted.iter().map(|(index, _)| *index)
    }

    /// Indices of the refused members with their refusals, in input order.
    pub fn refused(&self) -> &[(usize, SpaceDerivationError)] {
        &self.refused
    }

    pub fn into_parts(self) -> (ByIndex<SpaceDerivation>, ByIndex<SpaceDerivationError>) {
        (self.accepted, self.refused)
    }
}

/// Prepares and checks a batch in one fresh transaction from `begin`. Member
/// `index` is prepared by `prepare(txn, index)` against the rows the accepted
/// members before it wrote, then applied, so a name an earlier member of the
/// batch resolved or created resolves to that same entity: one batch never
/// proposes two entities for one name the resolver can settle. A refused
/// member is dropped and the remaining members are prepared and checked again
/// in a fresh transaction. Each transaction is rolled back. Every restart drops
/// one member, so a batch restarts at most [`MAX_DERIVATIONS_PER_RECORD`] times.
///
/// `prepare` refuses a member with `Ok(Err(refusal))` and ends the batch with
/// `Err`. A store fault ends the check with that fault instead of refusing the
/// member it surfaced in. A batch over [`MAX_DERIVATIONS_PER_RECORD`] is
/// refused whole.
pub fn prepare_space_derivations_restarting<E>(
    mut begin: impl FnMut() -> Result<StatementWriteTransaction, E>,
    count: usize,
    mut prepare: impl FnMut(
        &StatementWriteTransaction,
        usize,
    ) -> Result<Result<SpaceDerivation, SpaceDerivationError>, E>,
    keys: &dyn EntityKeys,
) -> Result<PreparedSpaceDerivations, E>
where
    E: From<SpaceDerivationError>,
{
    if count > MAX_DERIVATIONS_PER_RECORD {
        return Err(SpaceDerivationError::from(too_many()).into());
    }
    let mut remaining: Vec<usize> = (0..count).collect();
    let mut refused = Vec::new();
    'restart: loop {
        let txn = begin()?;
        let mut accepted: ByIndex<SpaceDerivation> = Vec::with_capacity(remaining.len());
        let mut check_lsn = None;
        for position in 0..remaining.len() {
            let index = remaining[position];
            let checked = prepare(&txn, index)?.and_then(|derivation| {
                let earlier: Vec<&SpaceDerivation> =
                    accepted.iter().map(|(_, member)| member).collect();
                commit_stage(CommitStage::CheckApply, || {
                    without_commit_stages(|| {
                        check_member(&txn, &earlier, &derivation, keys, &mut check_lsn)
                    })
                })
                .map(|_| derivation)
            });
            match checked {
                Ok(derivation) => accepted.push((index, derivation)),
                Err(error) if is_store_fault(&error) => return Err(error.into()),
                Err(error) => {
                    drop(txn);
                    refused.push((remaining.remove(position), error));
                    continue 'restart;
                }
            }
        }
        drop(txn);
        refused.sort_by_key(|(index, _)| *index);
        return Ok(PreparedSpaceDerivations { accepted, refused });
    }
}

fn check_members(
    db_txn: &StatementWriteTransaction,
    members: &[&SpaceDerivation],
    keys: &dyn EntityKeys,
) -> Vec<Result<SpaceDerivationApplied, SpaceDerivationError>> {
    let mut check_lsn = None;
    members
        .iter()
        .enumerate()
        .map(|(index, derivation)| {
            check_member(db_txn, &members[..index], derivation, keys, &mut check_lsn)
        })
        .collect()
}

/// Applies `derivation` in `db_txn` after the `earlier` members of its batch.
fn check_member(
    db_txn: &StatementWriteTransaction,
    earlier: &[&SpaceDerivation],
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
    check_lsn: &mut Option<Lsn>,
) -> Result<SpaceDerivationApplied, SpaceDerivationError> {
    let batch = owner(earlier.first().copied().unwrap_or(derivation));
    let repeated = earlier
        .iter()
        .any(|member| member.origin.key() == derivation.origin.key());
    require_batch_member(batch, owner(derivation), repeated)?;
    let lsn = match *check_lsn {
        Some(lsn) => lsn,
        None => *check_lsn.insert(next_check_lsn(db_txn)?),
    };
    apply_space_derivation_member(db_txn, derivation, keys, lsn, Some(earlier.len() as u32))
        .map(|(applied, _)| applied)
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

fn require_batch_member(
    batch: BatchOwner,
    member: BatchOwner,
    repeated: bool,
) -> Result<(), SpaceDerivationInvalid> {
    if member != batch {
        return Err(SpaceDerivationInvalid::MixedOwners);
    }
    if repeated {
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
            | SpaceDerivationError::Agency(crate::attribution::AgencyReadError::Space(
                crate::space_schema::SpaceSchemaError::Storage(_)
                    | crate::space_schema::SpaceSchemaError::Table(_)
            ))
    )
}
