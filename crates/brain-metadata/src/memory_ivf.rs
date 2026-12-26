//! Publication and load-time reconciliation of disk IVF list membership.

use std::collections::HashSet;
use std::convert::Infallible;
use std::error::Error;

use brain_core::MemoryId;
use brain_storage::vector_index::{
    ChunkPointer, Manifest, ManifestKind, SealedChunk, VectorIndexError, VectorIndexStore,
};

use crate::tables::memory_ivf_list::{
    applied, commit_manifest_placements, erasure_epoch_for_write, write_placements,
    CommittedPlacements, MemoryIvfListError, PlacementCommit,
};
use crate::MetadataDb;

#[derive(Debug, thiserror::Error)]
pub enum MemoryIvfError<E = Infallible> {
    #[error("cannot replace IVF view {expected}; current manifest {published:?}, applied membership {applied}")]
    RecentreSource {
        expected: u64,
        published: Option<u64>,
        applied: u64,
    },
    #[error("placement sequence {placements} does not match manifest sequence {manifest}")]
    SequenceMismatch { manifest: u64, placements: u64 },
    #[error("vector index operation failed: {0}")]
    VectorIndex(#[from] VectorIndexError),
    #[error("records membership sequence {applied} is ahead of manifest {published}")]
    AppliedAhead { applied: u64, published: u64 },
    #[error("could not begin a membership read transaction: {0}")]
    ReadTransaction(#[from] redb::TransactionError),
    #[error("could not read IVF membership: {0}")]
    MembershipRead(#[from] MemoryIvfListError),
    #[error("IVF publication was built at erasure epoch {built}, current epoch is {current}")]
    ErasureEpochChanged { built: u64, current: u64 },
    #[error("manifest {published} was published but its membership commit failed: {source}")]
    MembershipBehind {
        published: u64,
        #[source]
        source: MembershipCommitError,
    },
    #[cfg(feature = "test-hooks")]
    #[error("injected IVF publication interruption at {point:?}")]
    InjectedPublicationInterruption { point: PublicationInterruption },
    #[error("could not commit reconciled membership: {0}")]
    ReconciliationCommit(#[from] MembershipCommitError),
    #[error("could not open IVF chunk at byte {} in segment {}: {source}", pointer.offset(), pointer.segment())]
    OpenChunk {
        pointer: ChunkPointer,
        #[source]
        source: E,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum MembershipCommitError {
    #[error("could not begin a membership write transaction: {0}")]
    WriteTransaction(#[from] redb::TransactionError),
    #[error("could not apply IVF placements: {0}")]
    Placements(#[from] MemoryIvfListError),
    #[error("could not commit the membership transaction: {0}")]
    Commit(#[from] redb::CommitError),
}

#[derive(Debug, PartialEq, Eq)]
pub enum Reconciled {
    UpToDate,
    Applied {
        from: u64,
        to: u64,
        chunks_read: usize,
        placed: usize,
        skipped_without_vector: usize,
    },
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicationInterruption {
    BeforeManifestPublication,
    BeforeRecordsCommit,
}

#[cfg(feature = "test-hooks")]
thread_local! {
    static INTERRUPT_PUBLICATION: std::cell::Cell<Option<PublicationInterruption>> =
        const { std::cell::Cell::new(None) };
}

/// Interrupt publication on the thread that executes the publisher.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn interrupt_publication<T>(point: PublicationInterruption, publish: impl FnOnce() -> T) -> T {
    struct Restore(Option<PublicationInterruption>);

    impl Drop for Restore {
        fn drop(&mut self) {
            INTERRUPT_PUBLICATION.set(self.0);
        }
    }

    let _restore = Restore(INTERRUPT_PUBLICATION.replace(Some(point)));
    publish()
}

#[cfg(feature = "test-hooks")]
impl PublicationInterruption {
    fn checkpoint(self) -> Result<(), MemoryIvfError> {
        if INTERRUPT_PUBLICATION.get() == Some(self) {
            INTERRUPT_PUBLICATION.set(None);
            return Err(MemoryIvfError::InjectedPublicationInterruption { point: self });
        }
        Ok(())
    }
}

/// Sync the added chunks and publish the manifest before committing its
/// placements and applied sequence in one records-store transaction.
///
/// After publication, a membership failure leaves reconciliation to the next
/// load. C5-medium requires the snapshot's applied sequence to equal the
/// pinned view's sequence.
pub fn publish_with_membership(
    store: &mut VectorIndexStore,
    manifest: Manifest,
    db: &MetadataDb,
    commit: &PlacementCommit,
    erasure_epoch: u64,
) -> Result<CommittedPlacements, MemoryIvfError> {
    let sequence = manifest.sequence();
    if commit.sequence() != sequence {
        return Err(MemoryIvfError::SequenceMismatch {
            manifest: sequence,
            placements: commit.sequence(),
        });
    }

    let wtxn = db.write_txn().map_err(MembershipCommitError::from)?;
    let current = erasure_epoch_for_write(&wtxn)?;
    if current != erasure_epoch {
        return Err(MemoryIvfError::ErasureEpochChanged {
            built: erasure_epoch,
            current,
        });
    }

    #[cfg(feature = "test-hooks")]
    PublicationInterruption::BeforeManifestPublication.checkpoint()?;

    let replaces_base = manifest.kind() == ManifestKind::Base;
    if let Some(expected) = commit.recentered_from() {
        let published = store.chain().map(|chain| chain.sequence());
        let snapshot = db.read_txn()?;
        let applied = applied(&snapshot)?;
        if !replaces_base || published != Some(expected) || applied != expected {
            return Err(MemoryIvfError::RecentreSource {
                expected,
                published,
                applied,
            });
        }
        store.publish_retaining_history(manifest)?;
    } else {
        store.publish(manifest)?;
    }
    let behind = |source| MemoryIvfError::MembershipBehind {
        published: sequence,
        source,
    };
    let committed = commit_manifest_placements(&wtxn, commit, replaces_base)
        .map_err(|error| behind(error.into()))?;
    #[cfg(feature = "test-hooks")]
    PublicationInterruption::BeforeRecordsCommit.checkpoint()?;
    wtxn.commit().map_err(|error| behind(error.into()))?;
    Ok(committed)
}

/// Replay the surviving chunks published after the applied sequence. Chunk
/// reads and placement work are bounded by those publications, one
/// checkpoint's delta in normal operation.
///
/// Run on the build seat at view load. Chunk reads block, and the caller opens
/// and decodes the sealed chunk bytes. Placements and the applied sequence
/// commit together after all reads succeed.
pub fn reconcile_at_load<E: Error + 'static>(
    store: &VectorIndexStore,
    db: &MetadataDb,
    mut open_chunk: impl FnMut(ChunkPointer, SealedChunk<'_>) -> Result<Vec<(MemoryId, u32)>, E>,
) -> Result<Reconciled, MemoryIvfError<E>> {
    let Some(chain) = store.chain() else {
        return Ok(Reconciled::UpToDate);
    };
    let from = {
        let rtxn = db.read_txn()?;
        applied(&rtxn)?
    };
    let to = chain.sequence();
    if from > to {
        return Err(MemoryIvfError::AppliedAhead {
            applied: from,
            published: to,
        });
    }
    if from == to {
        return Ok(Reconciled::UpToDate);
    }

    // A pointer's latest change determines whether and when to replay it.
    let mut seen = HashSet::new();
    let mut chunks = Vec::new();
    for manifest in chain
        .deltas()
        .iter()
        .rev()
        .chain(std::iter::once(chain.base()))
        .take_while(|manifest| manifest.sequence() > from)
    {
        seen.extend(manifest.retired().iter().copied());
        chunks.extend(
            manifest
                .added()
                .iter()
                .rev()
                .copied()
                .filter(|pointer| seen.insert(*pointer))
                .map(|pointer| (manifest.sequence(), pointer)),
        );
    }
    drop(seen);

    let mut buffer = Vec::new();
    let base = chain.base().sequence();
    let wtxn = db.write_txn().map_err(MembershipCommitError::from)?;
    let committed = write_placements(&wtxn, to, (base > from).then_some(base), |writer| {
        for &(sequence, pointer) in chunks.iter().rev() {
            let chunk = store.read_chunk(pointer, &mut buffer)?;
            let placements = open_chunk(pointer, chunk)
                .map_err(|source| MemoryIvfError::OpenChunk { pointer, source })?;
            for (memory, list) in placements {
                writer.place(memory, list, sequence)?;
            }
        }
        Ok::<_, MemoryIvfError<E>>(())
    })?;
    wtxn.commit().map_err(MembershipCommitError::from)?;
    Ok(Reconciled::Applied {
        from,
        to,
        chunks_read: chunks.len(),
        placed: committed.placed(),
        skipped_without_vector: committed.skipped_without_vector(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::memory_ivf_list::{placement, Placement};
    use crate::tables::vector_pointer::{
        memory_vector_pointer_put, memory_vector_pointer_remove, SealedUnder, VectorPointer,
    };
    use crate::test_support::write_memory;
    use crate::RowScope;
    use brain_core::{NamespaceId, SpaceId};
    use brain_storage::frames::FRAME_NONCE_BYTES;
    use brain_storage::layout::SpacePaths;
    use brain_storage::namespace_catalog::NamespaceUuid;
    use brain_storage::vector_index::{IndexBinding, ManifestDraft};
    use brain_storage::{GenerationFileIdentity, SpaceIdentity};

    struct Fixture {
        db: MetadataDb,
        scope: RowScope,
        paths: SpacePaths,
        binding: IndexBinding,
        _dir: tempfile::TempDir,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let space = SpaceId(uuid::Uuid::new_v4());
            let paths = SpacePaths::at(dir.path(), space);
            paths.ensure_dirs().unwrap();
            let identity =
                SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::new_v4()).unwrap();
            Self {
                db: MetadataDb::open(dir.path().join("metadata.redb")).unwrap(),
                scope: RowScope::new(NamespaceId::from(7), space),
                paths,
                binding: IndexBinding::new(identity, GenerationFileIdentity::mint(), [7; 16]),
                _dir: dir,
            }
        }

        fn open_store(&self) -> VectorIndexStore {
            VectorIndexStore::open(self.paths.clone(), self.binding).unwrap()
        }

        fn memories_with_vectors(&self, slots: impl IntoIterator<Item = u64>) -> Vec<MemoryId> {
            let wtxn = self.db.write_txn().unwrap();
            let memories = slots
                .into_iter()
                .map(|slot| {
                    let id = MemoryId::pack(self.scope.namespace().raw(), slot, 1);
                    write_memory(&wtxn, self.scope, id).unwrap();
                    let pointer = VectorPointer::new(2, 4096, 0, SealedUnder::Space).unwrap();
                    memory_vector_pointer_put(&wtxn, id, pointer).unwrap();
                    id
                })
                .collect();
            wtxn.commit().unwrap();
            memories
        }

        fn membership(&self, memories: &[MemoryId]) -> (u64, Vec<Option<Placement>>) {
            let rtxn = self.db.read_txn().unwrap();
            let rows = memories
                .iter()
                .map(|&id| placement(&rtxn, id).unwrap())
                .collect();
            (applied(&rtxn).unwrap(), rows)
        }

        fn publish_base(&self, store: &mut VectorIndexStore, memory: MemoryId, list: u32) {
            let pointer = write_chunk(store, &[(memory, list)]);
            let manifest = finish(ManifestDraft::base(1, self.binding, vec![pointer]).unwrap());
            let mut commit = PlacementCommit::new(1);
            commit.place(memory, list);
            assert_eq!(
                publish_with_membership(store, manifest, &self.db, &commit, 0)
                    .unwrap()
                    .placed(),
                1
            );
        }
    }

    fn finish(draft: ManifestDraft) -> Manifest {
        draft.finish(&[0; FRAME_NONCE_BYTES], &[0]).unwrap()
    }

    fn write_chunk(store: &mut VectorIndexStore, rows: &[(MemoryId, u32)]) -> ChunkPointer {
        let mut payload = Vec::new();
        for &(memory, list) in rows {
            payload.extend_from_slice(&memory.to_be_bytes());
            payload.extend_from_slice(&list.to_be_bytes());
        }
        store
            .chunk_writer()
            .unwrap()
            .append(&[0; FRAME_NONCE_BYTES], &payload)
            .unwrap()
    }

    // An identity-sealed fixture row holds a 128-bit memory ID and a u32 list.
    fn decode_chunk(payload: &[u8]) -> Vec<(MemoryId, u32)> {
        let (rows, remainder) = payload.as_chunks::<{ size_of::<u128>() + size_of::<u32>() }>();
        assert!(remainder.is_empty());
        rows.iter()
            .map(|row| {
                let (memory, list) = row.split_at(size_of::<u128>());
                (
                    MemoryId::from_be_bytes(memory.try_into().unwrap()),
                    u32::from_be_bytes(list.try_into().unwrap()),
                )
            })
            .collect()
    }

    #[test]
    fn a_crash_between_manifest_publish_and_list_map_commit_leaves_every_row_findable() {
        let fixture = Fixture::new();
        let memories = fixture.memories_with_vectors(1..=3);
        let mut store = fixture.open_store();
        fixture.publish_base(&mut store, memories[0], 10);
        let added = [
            write_chunk(&mut store, &[(memories[1], 20)]),
            write_chunk(&mut store, &[(memories[2], 30)]),
        ];
        let delta =
            finish(ManifestDraft::delta(2, 1, fixture.binding, added.to_vec(), vec![]).unwrap());
        store.publish(delta).unwrap();
        drop(store);

        let store = fixture.open_store();
        let (applied_before, rows_before) = fixture.membership(&memories);
        assert_eq!(applied_before, 1);
        assert_eq!(rows_before[1..], [None, None]);

        let mut reads = Vec::new();
        let result = reconcile_at_load(&store, &fixture.db, |pointer, sealed| {
            reads.push(pointer);
            Ok::<_, Infallible>(decode_chunk(sealed.sealed()))
        })
        .unwrap();
        assert_eq!(reads, added);
        assert_eq!(
            result,
            Reconciled::Applied {
                from: 1,
                to: 2,
                chunks_read: 2,
                placed: 2,
                skipped_without_vector: 0,
            }
        );
        let (applied_after, rows) = fixture.membership(&memories);
        assert_eq!(applied_after, 2);
        for (row, expected) in rows.into_iter().zip([(10, 1), (20, 2), (30, 2)]) {
            let row = row.unwrap();
            assert_eq!((row.list(), row.placed_seq()), expected);
        }

        assert_eq!(
            reconcile_at_load::<Infallible>(&store, &fixture.db, |_, _| {
                panic!("an up-to-date view must not read chunks")
            })
            .unwrap(),
            Reconciled::UpToDate
        );
    }

    #[test]
    fn membership_commits_only_after_its_manifest_is_published() {
        let fixture = Fixture::new();
        let memories = fixture.memories_with_vectors(1..=2);
        let mut store = fixture.open_store();
        fixture.publish_base(&mut store, memories[0], 10);
        let before = fixture.membership(&memories);

        let mut placements = PlacementCommit::new(1);
        placements.place(memories[0], 20);
        placements.place(memories[1], 20);
        let stale = finish(ManifestDraft::base(1, fixture.binding, vec![]).unwrap());
        assert!(matches!(
            publish_with_membership(&mut store, stale, &fixture.db, &placements, 0),
            Err(MemoryIvfError::VectorIndex(
                VectorIndexError::StaleSequence {
                    published: 1,
                    offered: 1
                }
            ))
        ));
        assert_eq!(fixture.membership(&memories), before);

        let next = finish(ManifestDraft::base(2, fixture.binding, vec![]).unwrap());
        assert!(matches!(
            publish_with_membership(&mut store, next, &fixture.db, &placements, 0),
            Err(MemoryIvfError::SequenceMismatch {
                manifest: 2,
                placements: 1
            })
        ));
        assert_eq!(fixture.membership(&memories), before);
        assert_eq!(store.chain().unwrap().sequence(), 1);
        assert!(!fixture.paths.memory_ivf_manifest(2).exists());
        assert!(!fixture.paths.memory_ivf_manifest_staging(2).exists());
    }

    #[test]
    fn a_reconciliation_skips_memories_hard_forgotten_since_the_publish() {
        let fixture = Fixture::new();
        let memories = fixture.memories_with_vectors(1..=3);
        let mut store = fixture.open_store();
        fixture.publish_base(&mut store, memories[0], 10);
        let added = write_chunk(&mut store, &[(memories[1], 20), (memories[2], 20)]);
        let delta =
            finish(ManifestDraft::delta(2, 1, fixture.binding, vec![added], vec![]).unwrap());
        store.publish(delta).unwrap();
        drop(store);

        let wtxn = fixture.db.write_txn().unwrap();
        memory_vector_pointer_remove(&wtxn, memories[1]).unwrap();
        wtxn.commit().unwrap();

        let store = fixture.open_store();
        assert_eq!(
            reconcile_at_load(&store, &fixture.db, |_, sealed| {
                Ok::<_, Infallible>(decode_chunk(sealed.sealed()))
            })
            .unwrap(),
            Reconciled::Applied {
                from: 1,
                to: 2,
                chunks_read: 1,
                placed: 1,
                skipped_without_vector: 1,
            }
        );
        let (applied_after, rows) = fixture.membership(&memories);
        assert_eq!(applied_after, 2);
        assert_eq!(rows[1], None);
        assert_eq!(rows[2].unwrap().list(), 20);
    }

    #[test]
    fn a_manifest_ahead_of_the_recovered_records_places_only_rows_the_records_hold() {
        let fixture = Fixture::new();
        let durable = fixture.memories_with_vectors(1..=2);
        // The records store as a crash recovers it: copied while open, before
        // any later write reached its durable root.
        let recovered_path = fixture._dir.path().join("recovered.redb");
        std::fs::copy(fixture._dir.path().join("metadata.redb"), &recovered_path).unwrap();
        let newer = fixture.memories_with_vectors(3..=3)[0];

        // Chunks and manifests are synced before their membership commits, so
        // a crash can leave them describing rows the recovered records lack.
        let mut store = fixture.open_store();
        fixture.publish_base(&mut store, durable[0], 10);
        let added = write_chunk(&mut store, &[(durable[1], 20), (newer, 20)]);
        let delta =
            finish(ManifestDraft::delta(2, 1, fixture.binding, vec![added], vec![]).unwrap());
        store.publish(delta).unwrap();
        drop(store);

        let recovered = MetadataDb::open(&recovered_path).unwrap();
        let store = fixture.open_store();
        assert_eq!(
            reconcile_at_load(&store, &recovered, |_, sealed| {
                Ok::<_, Infallible>(decode_chunk(sealed.sealed()))
            })
            .unwrap(),
            Reconciled::Applied {
                from: 0,
                to: 2,
                chunks_read: 2,
                placed: 2,
                skipped_without_vector: 1,
            }
        );
        let rtxn = recovered.read_txn().unwrap();
        assert_eq!(applied(&rtxn).unwrap(), 2);
        for (memory, list) in [(durable[0], 10), (durable[1], 20)] {
            assert_eq!(placement(&rtxn, memory).unwrap().unwrap().list(), list);
        }
        assert_eq!(
            placement(&rtxn, newer).unwrap(),
            None,
            "no placement describes a row newer than the recovered records"
        );
        drop(rtxn);
        assert_eq!(
            reconcile_at_load::<Infallible>(&store, &recovered, |_, _| {
                panic!("a reconciled view must not read chunks again")
            })
            .unwrap(),
            Reconciled::UpToDate
        );
    }

    #[test]
    fn reconciliation_preserves_the_sequence_of_surviving_chunks() {
        let fixture = Fixture::new();
        let memories = fixture.memories_with_vectors(1..=4);
        let mut store = fixture.open_store();
        fixture.publish_base(&mut store, memories[0], 10);

        let later = write_chunk(&mut store, &[(memories[0], 30), (memories[1], 30)]);
        let earlier = write_chunk(&mut store, &[(memories[0], 20), (memories[2], 20)]);
        let additional = write_chunk(&mut store, &[(memories[3], 20)]);
        let retired = write_chunk(&mut store, &[(memories[1], 20)]);
        let base = finish(
            ManifestDraft::base(2, fixture.binding, vec![earlier, additional, retired]).unwrap(),
        );
        store.publish(base).unwrap();
        let delta = finish(
            ManifestDraft::delta(3, 2, fixture.binding, vec![later], vec![retired]).unwrap(),
        );
        store.publish(delta).unwrap();
        drop(store);

        let store = fixture.open_store();
        let before = fixture.membership(&memories);
        let result = reconcile_at_load(&store, &fixture.db, |pointer, sealed| {
            if pointer == later {
                return Err(std::io::Error::other("fixture could not open the chunk"));
            }
            Ok(decode_chunk(sealed.sealed()))
        });
        assert!(matches!(
            result,
            Err(MemoryIvfError::OpenChunk { pointer, .. }) if pointer == later
        ));
        assert_eq!(fixture.membership(&memories), before);

        let mut reads = Vec::new();
        let result = reconcile_at_load(&store, &fixture.db, |pointer, sealed| {
            reads.push(pointer);
            Ok::<_, Infallible>(decode_chunk(sealed.sealed()))
        })
        .unwrap();
        assert_eq!(reads, [earlier, additional, later]);
        assert_eq!(
            result,
            Reconciled::Applied {
                from: 1,
                to: 3,
                chunks_read: 3,
                placed: 5,
                skipped_without_vector: 0,
            }
        );
        let (applied_after, rows) = fixture.membership(&memories);
        assert_eq!(applied_after, 3);
        for (row, expected) in rows.into_iter().zip([(30, 3), (30, 3), (20, 2), (20, 2)]) {
            let row = row.unwrap();
            assert_eq!((row.list(), row.placed_seq()), expected);
        }
    }
}
