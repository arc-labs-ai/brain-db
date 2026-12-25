//! The background base build of a resident generation's disk IVF index:
//! every active vector is placed in exactly one sealed chunk of its key
//! domain, the published view loads under the shard's budget, and every
//! chunk reopens under the generation's keys.

use std::collections::BTreeMap;

use brain_metadata::tables::memory_ivf_list::placement;
use brain_planner::executor::{
    base_lists, open_chunk, ChunkOpen, DiskIvfState, IvfCalibration, KeyDomain,
    ResidentSpaceVectors, SpaceIvfKeys,
};
use brain_planner::query::RecallTarget;

use super::*;

/// Memories the build indexes: enough that the list count is neither one
/// nor one per row.
const MEMORIES: u64 = 200;
const SUBJECT: SubjectId = SubjectId::from_bytes([9; 16]);

/// A unit vector of its own for each slot, from a xorshift stream seeded by
/// the slot.
pub fn distinct_vector(slot: u64) -> [f32; brain_core::VECTOR_DIM] {
    let mut state = slot.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut vector = [0.0_f32; brain_core::VECTOR_DIM];
    for lane in &mut vector {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *lane = (state >> 40) as f32 / (1_u64 << 24) as f32 - 0.5;
    }
    let norm = vector.iter().map(|lane| lane * lane).sum::<f32>().sqrt();
    vector.iter_mut().for_each(|lane| *lane /= norm);
    vector
}

/// Encode memory `slot` with its own vector, sealed under the subject key
/// for even slots and the space key for odd ones.
async fn encode_distinct(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    slot: u64,
) {
    let subject = slot.is_multiple_of(2).then_some(SUBJECT);
    encode_vector(
        fixture,
        owner,
        drain,
        (slot, subject),
        distinct_vector(slot),
    )
    .await;
}

/// Encode memory `slot` with `embedding` by the fixture embedder's model, committed at LSN
/// `slot`, sealed under
/// `subject`'s key, or the space key without one.
pub async fn encode_vector(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    (slot, subject): (u64, Option<SubjectId>),
    embedding: [f32; brain_core::VECTOR_DIM],
) {
    let caller = fixture.caller(fixture.first, subject);
    let mut request = [0; 16];
    request[..8].copy_from_slice(&slot.to_le_bytes());
    let mut phase = fixture.memory_phase(fixture.first, &caller, slot, TEXT, None);
    let Phase::UpsertMemory {
        vector,
        embedding_model_fp,
        ..
    } = &mut phase
    else {
        panic!("a memory phase upserts a memory");
    };
    *vector = Some(Box::new(embedding));
    // Embedded by the model the fixture's recall embedder answers cues with.
    *embedding_model_fp = brain_embed::Dispatcher::fingerprint(&NativeFixtureEmbedder::default());
    let intent = fixture.intent_for_phase(fixture.first, RequestId::from(request), 11, phase);
    let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(slot));
    write.await.unwrap();
}

/// Join the shard after the test body and its shutdown finish.
pub fn run_until_complete<F: Future<Output = ()> + 'static>(
    body: impl FnOnce() -> F + Send + 'static,
) {
    glommio::LocalExecutorBuilder::default()
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

/// The index's state once the background build releases the shard seat.
pub async fn settled(owner: &SpaceOperations, vectors: &ResidentSpaceVectors) -> DiskIvfState {
    let _seat = owner.disk_ivf_build_seat.acquire().await.unwrap();
    vectors.disk_ivf().state()
}

#[test]
fn a_base_build_places_every_active_vector_once_in_a_chunk_its_keys_reopen() {
    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap()
            .with_vector_budget(u64::MAX),
        );
        for slot in 1..=MEMORIES {
            encode_distinct(&fixture, &owner, &drain, slot).await;
        }
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let vectors = Arc::clone(published.vectors());
        let calibration = IvfCalibration::new(
            RecallTarget::new(0.95).unwrap(),
            NonZeroUsize::new(10).unwrap(),
        );

        owner.start_disk_ivf_build(key, &vectors, calibration);
        assert!(
            !vectors.disk_ivf().begin_build(),
            "the started build is the generation's only one"
        );
        let lists = (4.0 * (MEMORIES as f64).sqrt()).ceil() as u64;
        assert_eq!(
            base_lists(NonZeroUsize::new(MEMORIES as usize).unwrap()).get() as u64,
            lists
        );
        assert_eq!(
            settled(&owner, &vectors).await,
            DiskIvfState::Ready {
                lists,
                codes: MEMORIES,
                dead: 0,
                seq: 1
            }
        );
        let view = vectors.disk_ivf().pin().unwrap();
        assert_eq!(owner.vector_budget.reserved(), view.resident_bytes());

        let read = published.read().unwrap();
        let records = read.records();
        let keys = SpaceIvfKeys::new(read.keys(), records.identity());
        let paths = records.frame_paths().unwrap();
        let mut chunked = BTreeMap::new();
        let mut domains = Vec::new();
        for (pointer, entry) in view.directory() {
            let segment = std::fs::read(paths.memory_ivf_chunk_segment(pointer.segment())).unwrap();
            let framed = &segment[pointer.offset() as usize..pointer.end().unwrap() as usize];
            let ChunkOpen::Codes(chunk) = open_chunk(&keys, *pointer, entry, framed).unwrap()
            else {
                panic!("a live key domain's chunk opens to its codes");
            };
            assert_eq!(chunk.rows(), entry.codes() as usize);
            let brain_planner::executor::ChunkLevel::L1 { list } = *entry.level() else {
                panic!("a base build writes only L1 chunks");
            };
            for row in 0..chunk.rows() {
                let memory = MemoryId::from_be_bytes(*chunk.key(row));
                assert_eq!(
                    chunked.insert(memory, (list, entry.domain())),
                    None,
                    "a memory is coded in exactly one chunk"
                );
            }
            domains.push(entry.domain());
        }
        assert!(domains.contains(&KeyDomain::Space));
        assert!(domains.contains(&KeyDomain::Subject(SUBJECT)));

        let expected: Vec<MemoryId> = (1..=MEMORIES).map(|slot| fixture.memory(slot)).collect();
        assert_eq!(chunked.keys().copied().collect::<Vec<_>>(), expected);
        records
            .with_scoped_snapshot(
                |error| panic!("snapshot: {error}"),
                |txn, _| {
                    for (memory, (list, domain)) in &chunked {
                        let placed = placement(txn, *memory).unwrap().unwrap();
                        assert_eq!((placed.list(), placed.placed_seq()), (*list, 1));
                        let subject = memory.slot().is_multiple_of(2).then_some(SUBJECT);
                        assert_eq!(
                            *domain,
                            subject.map_or(KeyDomain::Space, KeyDomain::Subject)
                        );
                    }
                    Ok::<_, ()>(())
                },
            )
            .unwrap();

        drop((view, read, vectors, published));
        owner.close().await;
    });
}

#[test]
fn a_reopened_base_repairs_membership_once_from_its_sealed_chunks() {
    use brain_metadata::memory_ivf::Reconciled;
    use brain_metadata::tables::memory_ivf_list::applied;
    use brain_planner::executor::{
        build_base, with_vector_snapshot_on, BaseRows, BuildError, DiskIvfView, VectorBudget,
    };
    use brain_storage::vector_index::{IndexBinding, VectorIndexStore};

    const RESTART_MEMORIES: u64 = 8;
    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (owner, drain) = fixture.owner();
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        for slot in 1..=RESTART_MEMORIES {
            encode_distinct(&fixture, &owner, &drain, slot).await;
        }
        let calibration = IvfCalibration::new(
            RecallTarget::new(0.95).unwrap(),
            NonZeroUsize::new(10).unwrap(),
        );
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let read = published.read().unwrap();

        // Stop after an actual production-sealed manifest has been synced.
        let (binding, resident_bytes) = brain_blocking::spawn(move || {
            let records = read.records();
            let keys = SpaceIvfKeys::new(read.keys(), records.identity());
            let budget = VectorBudget::new(u64::MAX);
            let snapshot = records.pin_snapshot().unwrap();
            let phase = snapshot.phase();
            let rows = with_vector_snapshot_on::<_, BuildError>(
                records,
                &phase,
                read.keys(),
                |snapshot| BaseRows::read(snapshot, &budget, calibration),
            )
            .unwrap();
            let binding = IndexBinding::new(
                records.identity(),
                records.records_file_identity(),
                rows.model_fingerprint(),
            );
            let paths = records.frame_paths().unwrap();
            let mut store = VectorIndexStore::open(paths.clone(), binding).unwrap();
            let trained = rows.train().unwrap();
            let base = with_vector_snapshot_on::<_, BuildError>(
                records,
                &phase,
                read.keys(),
                |snapshot| build_base(trained, snapshot, &mut store, &keys, 1, calibration),
            )
            .unwrap();
            let (manifest, _, _, _) = base.into_parts();
            store.publish(manifest).unwrap();
            assert_eq!(applied(phase.transaction()).unwrap(), 0);
            let view = DiskIvfView::load(
                store
                    .chain()
                    .unwrap()
                    .manifests()
                    .map(|manifest| (manifest.sequence(), manifest.as_bytes().to_vec()))
                    .collect(),
                &binding,
                &keys,
            )
            .unwrap();
            (binding, view.resident_bytes())
        })
        .await;
        drop(published);
        let watermark = owner.watermark.clone();
        owner.close().await;

        let (wal, _) = channel_wal_sink();
        let reopened = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                watermark,
            )
            .unwrap()
            .with_vector_budget(resident_bytes),
        );
        let published = reopened
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let vectors = Arc::clone(published.vectors());
        let read = published.read().unwrap();
        {
            let records = read.records();
            let budget = &reopened.vector_budget;
            let snapshot = records.pin_snapshot().unwrap();
            let phase = snapshot.phase();
            assert_eq!(applied(phase.transaction()).unwrap(), 0);
            assert!(
                matches!(
                    with_vector_snapshot_on::<_, BuildError>(
                        records,
                        &phase,
                        read.keys(),
                        |snapshot| { BaseRows::read(snapshot, budget, calibration) }
                    ),
                    Err(BuildError::OverBudget)
                ),
                "this shard budget can hold the view and cannot train a new one"
            );
        }
        assert!(vectors.disk_ivf().pin().is_none());
        reopened.start_disk_ivf_build(key, &vectors, calibration);
        assert!(matches!(
            settled(&reopened, &vectors).await,
            DiskIvfState::Ready {
                seq: 1,
                codes: RESTART_MEMORIES,
                ..
            }
        ));
        let pin = vectors.disk_ivf().pin().unwrap();
        let records = read.records();
        let expected = (1..=RESTART_MEMORIES).map(|slot| fixture.memory(slot));
        records
            .with_scoped_snapshot(
                |error| panic!("snapshot: {error}"),
                |txn, _| {
                    assert_eq!(applied(txn).unwrap(), pin.sequence());
                    for memory in expected {
                        assert_eq!(placement(txn, memory).unwrap().unwrap().placed_seq(), 1);
                    }
                    Ok::<_, ()>(())
                },
            )
            .unwrap();
        let store = VectorIndexStore::open(records.frame_paths().unwrap(), binding).unwrap();
        assert_eq!(
            records
                .reconcile_disk_ivf::<std::convert::Infallible>(&store, |_, _| {
                    panic!("an already reconciled base reads no chunks");
                })
                .unwrap(),
            Reconciled::UpToDate
        );

        drop((store, pin, read, vectors, published));
        reopened.close().await;
    });
}

#[test]
fn a_damaged_manifest_rebuilds_a_base_past_its_old_membership_frontier() {
    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap()
            .with_vector_budget(u64::MAX),
        );
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        for slot in 1..=MEMORIES {
            encode_distinct(&fixture, &owner, &drain, slot).await;
        }
        let calibration = IvfCalibration::new(
            RecallTarget::new(0.95).unwrap(),
            NonZeroUsize::new(10).unwrap(),
        );
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let paths = published.read().unwrap().records().frame_paths().unwrap();
        owner.start_disk_ivf_build(key, published.vectors(), calibration);
        assert!(matches!(
            settled(&owner, published.vectors()).await,
            DiskIvfState::Ready { seq: 1, .. }
        ));
        std::fs::write(paths.memory_ivf_manifest(1), b"torn manifest").unwrap();
        drop(published);
        let watermark = owner.watermark.clone();
        owner.close().await;

        let (wal, _) = channel_wal_sink();
        let reopened = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                watermark,
            )
            .unwrap()
            .with_vector_budget(u64::MAX),
        );
        let published = reopened
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        reopened.start_disk_ivf_build(key, published.vectors(), calibration);
        assert!(matches!(
            settled(&reopened, published.vectors()).await,
            DiskIvfState::Ready {
                seq: 2,
                codes: MEMORIES,
                ..
            }
        ));
        let paths = published.read().unwrap().records().frame_paths().unwrap();
        assert!(paths.memory_ivf_manifest(2).exists());
        assert!(!paths.memory_ivf_manifest(1).exists());
        drop(published);
        reopened.close().await;
    });
}
