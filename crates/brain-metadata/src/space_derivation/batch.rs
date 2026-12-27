//! Several derivations of one space applied as one record.
//!
//! A batch is one or more derivations of one space identity and namespace
//! with distinct origins, bounded by the bytes of its WAL record alone. Each
//! member is applied once, in record order, at the record's LSN. A member the
//! apply refuses is left out and the rest are applied again without it, so a
//! record commits every member it does not refuse, advances the generation's
//! next LSN once, and records the shared LSN in every applied member's
//! receipt. Replay takes the same path, so a record replays to the members its
//! live commit applied.

use std::borrow::Cow;
use std::collections::HashSet;

use brain_core::commit_counts;
use brain_core::derivation_timing::{commit_stage, CommitStage};
use brain_core::NamespaceId;
use brain_storage::{
    wal::{
        payload::{SpaceDerivationBody, SpaceDerivationOrigin, SpaceDerivationPayload},
        Lsn,
    },
    SpaceIdentity,
};

use crate::StatementWriteTransaction;

use super::{
    advance_next_lsn, apply_space_derivation_member, open_derivation_text, DerivationHistory,
    DerivationOrigin, DerivationSeal, SpaceDerivation, SpaceDerivationApplied,
    SpaceDerivationError, SpaceDerivationInvalid, SpaceDerivationOutcome,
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
use crate::tables::scope::RowScope;

/// The placeholder LSN for a standalone graph check.
pub const CHECK_LSN: Lsn = Lsn(1);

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

/// What one member of a committed record came to: applied, or refused by its
/// apply and left out of the record's commit. An erased-subject entry of a
/// WAL record has no outcome.
pub type MemberCommit = Result<SpaceDerivationApplied, SpaceDerivationError>;

/// Applies every member in order, advances the next LSN, and commits atomically.
/// The returned graph outcomes omit erased-subject entries.
/// An empty, mixed-owner or repeated-origin batch commits nothing.
/// A record with only erased-subject entries preserves its prepared clock
/// and leaves the next LSN untouched.
/// Any refusal ends the commit; [`commit_space_derivations_settling`] leaves a
/// refused member out instead.
pub fn commit_space_derivations<'a>(
    txn: StatementWriteTransaction,
    batch: impl Into<SpaceDerivationBatch<'a>>,
    keys: &dyn EntityKeys,
    lsn: Lsn,
) -> Result<Vec<SpaceDerivationApplied>, SpaceDerivationError> {
    let applied = apply_members(txn, &batch.into(), keys, lsn, &HashSet::new())
        .map_err(|refused| refused.error)?;
    Ok(applied.into_iter().map(|(_, applied)| applied).collect())
}

/// Applies the members of `batch` once each, in order, in one transaction
/// from `begin`, and commits it. A member whose apply is refused for a cause
/// of its own leaves the transaction uncommitted; the members are applied
/// again in a fresh transaction without it, so each restart leaves out one
/// more member and a batch restarts at most once per member. A store fault,
/// an empty, mixed-owner or repeated-origin batch ends the commit. Answers
/// one outcome per member in order, erased-subject entries left out.
pub fn commit_space_derivations_settling<'a, E>(
    mut begin: impl FnMut() -> Result<StatementWriteTransaction, E>,
    batch: impl Into<SpaceDerivationBatch<'a>>,
    keys: &dyn EntityKeys,
    lsn: Lsn,
) -> Result<Vec<MemberCommit>, E>
where
    E: From<SpaceDerivationError>,
{
    let batch = batch.into();
    let mut refused: Vec<(usize, SpaceDerivationError)> = Vec::new();
    loop {
        let skipped: HashSet<usize> = refused.iter().map(|(index, _)| *index).collect();
        match apply_members(begin()?, &batch, keys, lsn, &skipped) {
            Ok(applied) => return Ok(merge_outcomes(applied, refused)),
            Err(Refusal {
                index: Some(index),
                error,
            }) if !is_store_fault(&error) => refused.push((index, error)),
            Err(Refusal { error, .. }) => return Err(error.into()),
        }
    }
}

/// The applied members, each by its batch index, and the refused members
/// placed back at their indices.
fn merge_outcomes(
    applied: Vec<(usize, SpaceDerivationApplied)>,
    mut refused: Vec<(usize, SpaceDerivationError)>,
) -> Vec<MemberCommit> {
    let mut outcomes: Vec<(usize, MemberCommit)> = applied
        .into_iter()
        .map(|(index, applied)| (index, Ok(applied)))
        .chain(refused.drain(..).map(|(index, error)| (index, Err(error))))
        .collect();
    outcomes.sort_by_key(|(index, _)| *index);
    outcomes.into_iter().map(|(_, outcome)| outcome).collect()
}

/// Why a batch did not commit: the member that refused, or `None` when the
/// batch itself or the store refused.
struct Refusal {
    index: Option<usize>,
    error: SpaceDerivationError,
}

impl Refusal {
    fn batch(error: impl Into<SpaceDerivationError>) -> Self {
        Self {
            index: None,
            error: error.into(),
        }
    }
}

/// Applies every member not in `skipped` once, in order, in `txn`, advances
/// the next LSN and commits. Answers each applied member by its batch index.
fn apply_members(
    txn: StatementWriteTransaction,
    batch: &SpaceDerivationBatch<'_>,
    keys: &dyn EntityKeys,
    lsn: Lsn,
    skipped: &HashSet<usize>,
) -> Result<Vec<(usize, SpaceDerivationApplied)>, Refusal> {
    let (count, batch_owner, prepared_at) = match batch {
        SpaceDerivationBatch::Graphs(graphs) => (
            graphs.len(),
            owner(
                graphs
                    .first()
                    .ok_or(Refusal::batch(SpaceDerivationInvalid::EmptyBatch))?,
            ),
            graphs
                .iter()
                .map(SpaceDerivation::at_unix_nanos)
                .max()
                .unwrap_or_default(),
        ),
        SpaceDerivationBatch::Record(record) => (
            record.entries().len(),
            (record.identity(), record.local_namespace()),
            record.recorded_at_unix_nanos(),
        ),
    };
    if lsn.raw() == 0 {
        return Err(Refusal::batch(SpaceDerivationError::MissingLsn));
    }
    let mut seen = HashSet::with_capacity(count);
    let mut applied = Vec::new();
    let mut history = DerivationHistory::default();
    let scope = RowScope::new(batch_owner.1, batch_owner.0.space());
    let mut recorded_at = prepared_at;
    for index in 0..count {
        let graph = match batch {
            SpaceDerivationBatch::Graphs(graphs) => {
                let graph = &graphs[index];
                register_member(&mut seen, batch_owner, owner(graph), graph.origin.key())
                    .map_err(Refusal::batch)?;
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
                register_member(&mut seen, batch_owner, batch_owner, origin.key())
                    .map_err(Refusal::batch)?;
                if skipped.contains(&index) {
                    continue;
                }
                let subject = entry.subject().map(SubjectId::from_bytes);
                // An assertion set cites its source text, read from the
                // memory it was derived from.
                let text = match (origin, entry.body()) {
                    (
                        DerivationOrigin::Extraction { memory_id },
                        SpaceDerivationBody::AssertionSet(_),
                    ) => open_derivation_text(&txn, keys, memory_id).map_err(Refusal::batch)?,
                    _ => None,
                };
                let source_text = text.as_ref().map(|text| text.as_str());
                match SpaceDerivation::open(
                    record.identity(),
                    record.local_namespace(),
                    origin,
                    subject,
                    entry.stamp(),
                    DerivationSeal {
                        bytes: entry.body().as_bytes(),
                        source_text,
                    },
                    keys,
                ) {
                    Ok(graph) => {
                        graph.check_wal_body(entry.body()).map_err(Refusal::batch)?;
                        Cow::Owned(graph)
                    }
                    Err(SpaceDerivationError::Seal(MentionKeyError::NoSubjectKey))
                        if subject.is_some_and(|id| {
                            keys.subject_key_state(id) == SubjectKeyState::Erased
                        }) =>
                    {
                        continue;
                    }
                    Err(error) => return Err(Refusal::batch(error)),
                }
            }
        };
        if skipped.contains(&index) {
            continue;
        }
        let (outcome, events) = commit_stage(CommitStage::MemberApply, || {
            txn.with_graph_versions(scope, SpaceDerivationError::from, |txn| {
                apply_space_derivation_member(txn, &graph, keys, lsn, Some(applied.len() as u32))
            })
        })
        .map_err(|error| Refusal {
            index: Some(index),
            error,
        })?;
        if !matches!(outcome.outcome(), SpaceDerivationOutcome::ExactRepeat(_)) {
            let ordinal = u32::try_from(index).map_err(|_| {
                Refusal::batch(SpaceDerivationInvalid::TooMany {
                    what: "derivation members",
                    limit: u32::MAX as usize,
                })
            })?;
            recorded_at = txn
                .stage_statement_publication(scope, lsn, ordinal, prepared_at, Some(keys))
                .map_err(Refusal::batch)?;
        }
        history.extend(events);
        applied.push((index, outcome));
    }
    if applied.is_empty() {
        commit_stage(CommitStage::RedbCommit, || {
            txn.commit_empty_record_frame(scope, lsn, prepared_at)
        })
        .map_err(Refusal::batch)?;
    } else {
        commit_stage(
            CommitStage::History,
            || -> Result<(), SpaceDerivationError> {
                history.append(&txn, recorded_at, lsn)?;
                advance_next_lsn(&txn, lsn)?;
                Ok(())
            },
        )
        .map_err(Refusal::batch)?;
        commit_stage(CommitStage::RedbCommit, || txn.commit()).map_err(Refusal::batch)?;
        commit_counts::group_committed();
    }
    Ok(applied)
}

fn register_member(
    seen: &mut HashSet<BatchOrigin>,
    batch: BatchOwner,
    member: BatchOwner,
    origin: BatchOrigin,
) -> Result<(), SpaceDerivationInvalid> {
    require_batch_member(batch, member, seen.contains(&origin))?;
    seen.insert(origin);
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space_derivation::{read_space_derivation_receipt, DerivationSettlement};
    use crate::tables::entity_mention::{fixture_entity_keys, InMemoryEntityKeys, FIXTURE_SUBJECT};
    use crate::tables::next_lsn::NEXT_LSN_TABLE;
    use crate::{FailureCause, MetadataDb, OwnerRefusal};
    use brain_core::derivation_order::{DerivationStamp, OriginKey};
    use brain_core::{MemoryId, SessionId, SpaceId};
    use brain_storage::wal::payload::SpaceDerivationEntry;
    use brain_storage::NamespaceUuid;
    use redb::{ReadableTable, TableError};

    #[test]
    fn derivation_replay_preserves_clock_after_erased_frames() {
        let dir = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(7);
        let new_space = || {
            SpaceIdentity::new(
                NamespaceUuid::allocate(),
                SpaceId::new(),
                uuid::Uuid::now_v7(),
            )
            .unwrap()
        };
        let identity = new_space();
        let sibling = new_space();
        let scope = RowScope::new(namespace, identity.space());
        let sibling_scope = RowScope::new(namespace, sibling.space());
        let memory = |slot| MemoryId::pack(namespace.raw(), slot, 1);
        let graph = |identity, slot, at, subject, session| {
            SpaceDerivation::new(
                identity,
                namespace,
                DerivationOrigin::Extraction {
                    memory_id: memory(slot),
                },
                subject,
                session,
                DerivationStamp::new(OriginKey::new(1).unwrap(), at).unwrap(),
                DerivationSettlement::Abandoned {
                    cause: FailureCause::InvalidData,
                    reason: "source revision declined".into(),
                },
            )
            .unwrap()
        };
        let unavailable =
            |slot, at| graph(identity, slot, at, Some(FIXTURE_SUBJECT), SessionId::NONE);
        let survivor = graph(identity, 3, 10, None, SessionId::NONE);
        let sibling_member = graph(sibling, 4, 11, None, SessionId::NONE);
        let mut keys = fixture_entity_keys();
        let seal = |graphs: &[SpaceDerivation], keys: &dyn EntityKeys| {
            let entries = graphs
                .iter()
                .map(|graph| {
                    let DerivationOrigin::Extraction { memory_id } = graph.origin() else {
                        panic!("fixture settles source extractions");
                    };
                    SpaceDerivationEntry::new(
                        SpaceDerivationOrigin::Extraction { memory_id },
                        graph.stamp(),
                        graph.subject().map(SubjectId::to_bytes),
                        graph.seal_wal_body(keys).unwrap(),
                    )
                    .unwrap()
                })
                .collect();
            SpaceDerivationPayload::new(graphs[0].identity(), namespace, entries).unwrap()
        };
        let first = [unavailable(1, 90)];
        let second = [unavailable(2, 20), survivor];
        let first_frame = seal(&first, &keys);
        let second_frame = seal(&second, &keys);
        let repeat_with_regressed_order = seal(&[unavailable(1, 900)], &keys);
        let unknown_keys = InMemoryEntityKeys::new([0x5a; 32]);
        let commit = |db: &MetadataDb, frame, keys: &dyn EntityKeys, lsn| {
            commit_space_derivations_settling(
                || Ok::<_, SpaceDerivationError>(db.statement_write_txn().unwrap()),
                frame,
                keys,
                Lsn(lsn),
            )
        };
        let path = |name| dir.path().join(name);
        let open = |name| {
            let db = MetadataDb::open(path(name)).unwrap();
            let txn = db.write_txn().unwrap();
            for id in [1, 2, 3] {
                crate::test_support::write_memory(&txn, scope, memory(id)).unwrap();
            }
            crate::test_support::write_memory(&txn, sibling_scope, memory(4)).unwrap();
            txn.commit().unwrap();
            db
        };
        let published = |db: &MetadataDb, scope| {
            StatementWriteTransaction::published_record(&db.read_txn().unwrap(), scope).unwrap()
        };
        let assert_empty = |db: &MetadataDb| {
            assert_eq!(published(db, scope), None, "no logical publication");
            let read = db.read_txn().unwrap();
            for slot in 1..=3 {
                let origin = DerivationOrigin::Extraction {
                    memory_id: memory(slot),
                };
                assert_eq!(
                    read_space_derivation_receipt(&read, identity, origin).unwrap(),
                    None
                );
            }
            match read.open_table(NEXT_LSN_TABLE) {
                Ok(table) => assert!(table.get(()).unwrap().is_none()),
                Err(TableError::TableDoesNotExist(_)) => {}
                Err(error) => panic!("{error}"),
            }
            assert!(!db
                .statement_write_txn()
                .unwrap()
                .covers_replayed_phase(scope, Lsn(7))
                .unwrap());
        };

        let live = open("live.redb");
        // The durable frame's source fails the live owner's admission.
        let live_first = commit(&live, SpaceDerivationBatch::Graphs(&first), &keys, 7).unwrap();
        assert!(matches!(
            &live_first[..],
            [Err(SpaceDerivationError::Assertion(
                OwnerRefusal::WrongScope
            ))]
        ));
        assert_empty(&live);
        drop(live);

        let replay = open("replay.redb");
        assert!(matches!(
            commit(
                &replay,
                SpaceDerivationBatch::Record(&repeat_with_regressed_order),
                &unknown_keys,
                6
            ),
            Err(SpaceDerivationError::Seal(MentionKeyError::NoSubjectKey))
        ));
        assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        assert!(commit(
            &replay,
            SpaceDerivationBatch::Record(&first_frame),
            &keys,
            7
        )
        .unwrap()
        .is_empty());
        assert!(commit(
            &replay,
            SpaceDerivationBatch::Record(&repeat_with_regressed_order),
            &keys,
            7
        )
        .unwrap()
        .is_empty());
        assert_empty(&replay);
        drop(replay);

        let live = MetadataDb::open(path("live.redb")).unwrap();
        let replay = MetadataDb::open(path("replay.redb")).unwrap();
        let live_second = commit(
            &live,
            SpaceDerivationBatch::Graphs(&second),
            &fixture_entity_keys(),
            8,
        )
        .unwrap();
        assert!(matches!(
            &live_second[..],
            [
                Err(SpaceDerivationError::Assertion(OwnerRefusal::WrongScope)),
                Ok(_)
            ]
        ));
        let replay_second = commit(
            &replay,
            SpaceDerivationBatch::Record(&second_frame),
            &keys,
            8,
        )
        .unwrap();
        assert!(matches!(&replay_second[..], [Ok(_)]));
        assert_eq!(published(&live, scope), Some((90, 8, 1)));
        assert_eq!(published(&replay, scope), published(&live, scope));
        assert!(commit(
            &replay,
            SpaceDerivationBatch::Record(&repeat_with_regressed_order),
            &keys,
            7
        )
        .unwrap()
        .is_empty());
        let read = replay.read_txn().unwrap();
        for missing in [&first[0], &second[0]] {
            assert_eq!(
                read_space_derivation_receipt(&read, identity, missing.origin()).unwrap(),
                None
            );
        }
        assert_eq!(published(&replay, scope), Some((90, 8, 1)));
        commit(
            &replay,
            SpaceDerivationBatch::Graphs(&[sibling_member]),
            &keys,
            9,
        )
        .unwrap();
        assert_eq!(published(&replay, sibling_scope), Some((11, 9, 0)));
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn derivation_replay_preserves_clock_after_erased_frames_without_publishing_terms() {
        use crate::recovery::reclaim::open_lifecycle_records;
        use crate::tables::lexical_postings::{generation_term_frontier, lexical_key_id};
        use crate::{AnalyzerFingerprint, LexicalAnalyzer};
        use std::sync::Arc;

        struct Analyzer;
        impl LexicalAnalyzer for Analyzer {
            fn fingerprint(&self) -> AnalyzerFingerprint {
                AnalyzerFingerprint::new([1; 32])
            }

            fn terms(&self, text: &str, out: &mut Vec<String>) {
                out.extend(text.split_whitespace().map(str::to_owned));
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, _) = open_lifecycle_records(dir.path());
        let namespace = NamespaceId::from(1);
        let identity = pin.identity();
        let scope = RowScope::new(namespace, identity.space());
        let mut keys = fixture_entity_keys();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let stamp = DerivationStamp::new(OriginKey::new(1).unwrap(), 90).unwrap();
        let graph = SpaceDerivation::new(
            identity,
            namespace,
            DerivationOrigin::Extraction { memory_id },
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            stamp,
            DerivationSettlement::Abandoned {
                cause: FailureCause::InvalidData,
                reason: "source revision declined".into(),
            },
        )
        .unwrap();
        let entry = SpaceDerivationEntry::new(
            SpaceDerivationOrigin::Extraction { memory_id },
            stamp,
            Some(FIXTURE_SUBJECT.to_bytes()),
            graph.seal_wal_body(&keys).unwrap(),
        )
        .unwrap();
        let frame = SpaceDerivationPayload::new(identity, namespace, vec![entry]).unwrap();
        assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        let terms = || {
            let read = db.read_txn().unwrap();
            (
                generation_term_frontier(&read).unwrap(),
                lexical_key_id(&read).unwrap(),
            )
        };
        let before = terms();
        assert_eq!(before, (Lsn::ZERO, None));
        let txn = db
            .statement_write_txn_with_generation_terms(scope, Lsn(7), Arc::new(Analyzer), &keys)
            .unwrap();
        let applied = commit_space_derivations(txn, &frame, &keys, Lsn(7)).unwrap();
        assert!(applied.is_empty());
        assert_eq!(
            terms(),
            before,
            "empty replay leaves generation terms untouched"
        );
    }

    #[test]
    fn refused_members_leave_no_publication_stamp() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        let db = MetadataDb::open(&path).unwrap();
        let namespace = NamespaceId::from(7);
        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let scope = RowScope::new(namespace, identity.space());
        let keys = fixture_entity_keys();
        let txn = db.write_txn().unwrap();
        let graphs = [
            (1, 17, SessionId::NONE),
            (2, 31, SessionId(2)),
            (3, 23, SessionId::NONE),
        ]
        .map(|(slot, at, session)| {
            let memory = MemoryId::pack(namespace.raw(), slot, 1);
            crate::test_support::write_memory(&txn, scope, memory).unwrap();
            SpaceDerivation::new(
                identity,
                namespace,
                DerivationOrigin::Extraction { memory_id: memory },
                None,
                session,
                DerivationStamp::new(OriginKey::new(1).unwrap(), at).unwrap(),
                DerivationSettlement::Abandoned {
                    cause: FailureCause::InvalidData,
                    reason: "source revision declined".into(),
                },
            )
            .unwrap()
        });
        txn.commit().unwrap();
        let lsn = Lsn(7);
        assert!(matches!(
            commit_space_derivations(db.statement_write_txn().unwrap(), &graphs, &keys, lsn),
            Err(SpaceDerivationError::Assertion(OwnerRefusal::WrongScope)),
        ));
        drop(db);
        let db = MetadataDb::open(&path).unwrap();
        let frontier = |scope| {
            StatementWriteTransaction::published_record(&db.read_txn().unwrap(), scope).unwrap()
        };
        assert_eq!(frontier(scope), None);

        let outcomes = commit_space_derivations_settling(
            || Ok::<_, SpaceDerivationError>(db.statement_write_txn().unwrap()),
            &graphs,
            &keys,
            lsn,
        )
        .unwrap();
        assert!(matches!(
            outcomes.as_slice(),
            [
                Ok(_),
                Err(SpaceDerivationError::Assertion(OwnerRefusal::WrongScope)),
                Ok(_)
            ]
        ));
        assert_eq!(
            frontier(scope),
            Some((31, 7, 2)),
            "WAL coordinates of the final survivor"
        );
        assert_eq!(
            frontier(RowScope::new(NamespaceId::from(8), scope.space())),
            None
        );

        let repeats = commit_space_derivations(
            db.statement_write_txn().unwrap(),
            &[graphs[0].clone(), graphs[2].clone()],
            &keys,
            Lsn(8),
        )
        .unwrap();
        assert!(repeats
            .iter()
            .all(|member| matches!(member.outcome(), SpaceDerivationOutcome::ExactRepeat(_))));
        assert_eq!(frontier(scope), Some((31, 7, 2)));
    }
}
