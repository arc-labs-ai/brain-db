//! The background base build of a resident generation's disk IVF index:
//! every active vector is placed in exactly one sealed chunk of its key
//! domain, the published view loads under the shard's budget, and every
//! chunk reopens under the generation's keys.

use std::collections::BTreeMap;

use brain_metadata::memory_ivf::PublicationInterruption;
use brain_metadata::tables::memory_ivf_list::placement;
use brain_planner::executor::{
    base_lists, open_chunk, ChunkOpen, DiskIvfState, IvfCalibration, KeyDomain,
    ResidentSpaceVectors, SpaceIvfKeys,
};
use brain_planner::query::RecallTarget;
use brain_storage::vector_index::ChunkPointer;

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
    let (caller, intent) = vector_intent(fixture, (slot, subject), embedding);
    let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(slot));
    write.await.unwrap();
}

fn vector_intent(
    fixture: &Fixture,
    (slot, subject): (u64, Option<SubjectId>),
    embedding: [f32; brain_core::VECTOR_DIM],
) -> (RequestCaller, SpaceEncodeIntent) {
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
    (caller, intent)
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
        let writer = published.records().try_write(published.identity()).unwrap();
        assert_eq!(
            writer
                .reconcile_disk_ivf::<std::convert::Infallible>(&store, |_, _| {
                    panic!("an already reconciled base reads no chunks");
                })
                .unwrap(),
            Reconciled::UpToDate
        );

        drop((store, writer, pin, read, vectors, published));
        reopened.close().await;
    });
}

#[test]
fn a_durable_manifest_is_rolled_forward_whole_after_an_interrupted_publication() {
    publication_interruption(PublicationInterruption::BeforeRecordsCommit);
}

#[test]
fn an_interruption_before_the_manifest_link_preserves_the_previous_view() {
    publication_interruption(PublicationInterruption::BeforeManifestPublication);
}

fn publication_interruption(point: PublicationInterruption) {
    use brain_metadata::memory_ivf::MemoryIvfError;

    const ROWS: u64 = 8;
    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let open_owner = || {
            let (wal, drain) = channel_wal_sink();
            let owner = SpaceOperations::new(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap()
            .with_vector_budget(u64::MAX);
            (Arc::new(owner), drain)
        };
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let calibration = erasure_calibration();
        let (owner, drain) = open_owner();
        for slot in 1..=ROWS {
            encode_distinct(&fixture, &owner, &drain, slot).await;
        }
        let memories: Vec<_> = (1..=ROWS).map(|slot| fixture.memory(slot)).collect();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        owner.start_disk_ivf_build(key, published.vectors(), calibration);
        assert!(matches!(
            settled(&owner, published.vectors()).await,
            DiskIvfState::Ready { codes: ROWS, .. }
        ));
        let baseline = served_publication(&published);
        let baseline_membership = publication_membership(&published, &memories);
        assert_eq!(baseline_membership.0, baseline.0);

        let paths = published.read().unwrap().records().frame_paths().unwrap();
        let attempted_sequence = baseline.0 + 1;
        let (attempted_chunks, result) =
            publish_base_from_snapshot(&published, calibration, attempted_sequence, Some(point))
                .await;
        assert!(matches!(
            result,
            Err(MemoryIvfError::InjectedPublicationInterruption { point: reached })
                if reached == point
        ));
        let attempted = (attempted_sequence, attempted_chunks);
        assert!(!attempted.1.is_empty());
        assert!(attempted.1.iter().all(|pointer| {
            paths.memory_ivf_chunk_segment(pointer.segment()).is_file()
                && baseline
                    .1
                    .iter()
                    .all(|old| old.segment() != pointer.segment())
        }));
        let durable = point == PublicationInterruption::BeforeRecordsCommit;
        assert_eq!(
            paths.memory_ivf_manifest(attempted_sequence).is_file(),
            durable
        );
        drop((published, drain));
        owner.close().await;

        let (reopened, drain) = open_owner();
        let published = reopened
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        // The space's paths are anchored at the directory the open holds.
        let paths = published.read().unwrap().records().frame_paths().unwrap();
        assert_eq!(
            publication_membership(&published, &memories),
            baseline_membership,
            "the records transaction must still have the baseline membership before recovery"
        );
        reopened.start_disk_ivf_build(key, published.vectors(), calibration);
        assert!(matches!(
            settled(&reopened, published.vectors()).await,
            DiskIvfState::Ready { codes: ROWS, .. }
        ));
        if !durable {
            assert_served_publication(&published, &baseline, &memories);
            assert_eq!(
                publication_membership(&published, &memories),
                baseline_membership
            );
            assert!(paths.memory_ivf_manifest(baseline.0).is_file());
            assert_publication_retired(&paths, &attempted);
            drop((published, drain));
            reopened.close().await;
            return;
        }

        assert_served_publication(&published, &attempted, &memories);
        assert_publication_retired(&paths, &baseline);

        let successor_sequence = attempted_sequence + 1;
        let (successor_chunks, successor) =
            publish_base_from_snapshot(&published, calibration, successor_sequence, None).await;
        let disk = published.vectors().disk_ivf();
        let predecessor = disk.pin().unwrap();
        assert!(disk.install_recentered(
            &predecessor,
            successor.unwrap(),
            &*reopened.vector_budget
        ));
        let successor = (successor_sequence, successor_chunks);
        assert_served_publication(&published, &successor, &memories);
        let successor_membership = publication_membership(&published, &memories);
        drop((predecessor, published, drain));
        reopened.close().await;

        let (reopened, drain) = open_owner();
        let published = reopened
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        reopened.start_disk_ivf_build(key, published.vectors(), calibration);
        assert!(matches!(
            settled(&reopened, published.vectors()).await,
            DiskIvfState::Ready { codes: ROWS, .. }
        ));
        assert_served_publication(&published, &successor, &memories);
        assert_eq!(
            publication_membership(&published, &memories),
            successor_membership
        );
        drop((published, drain));
        reopened.close().await;
    });
}

fn publication_membership(
    published: &PublishedRead,
    memories: &[MemoryId],
) -> (u64, Vec<brain_metadata::tables::memory_ivf_list::Placement>) {
    use brain_metadata::tables::memory_ivf_list::applied;

    published
        .read()
        .unwrap()
        .records()
        .with_scoped_snapshot(
            |error| panic!("snapshot: {error}"),
            |txn, _| {
                let rows = memories
                    .iter()
                    .map(|memory| placement(txn, *memory).unwrap().unwrap())
                    .collect();
                Ok::<_, ()>((applied(txn).unwrap(), rows))
            },
        )
        .unwrap()
}

fn served_publication(published: &PublishedRead) -> (u64, Vec<ChunkPointer>) {
    let view = published.vectors().disk_ivf().pin().unwrap();
    (
        view.sequence(),
        view.directory()
            .iter()
            .map(|(pointer, _)| *pointer)
            .collect(),
    )
}

fn assert_served_publication(
    published: &PublishedRead,
    expected: &(u64, Vec<ChunkPointer>),
    memories: &[MemoryId],
) {
    let (sequence, pointers) = served_publication(published);
    assert_eq!(
        sequence, expected.0,
        "the served manifest must be the durable publication"
    );
    assert_eq!(
        pointers, expected.1,
        "the served chunk directory must exactly match the manifest"
    );

    let view = published.vectors().disk_ivf().pin().unwrap();
    let read = published.read().unwrap();
    let records = read.records();
    let keys = SpaceIvfKeys::new(read.keys(), records.identity());
    let paths = records.frame_paths().unwrap();
    let mut coded = BTreeMap::new();
    for (pointer, entry) in view.directory() {
        let segment = std::fs::read(paths.memory_ivf_chunk_segment(pointer.segment())).unwrap();
        let framed = &segment[pointer.offset() as usize..pointer.end().unwrap() as usize];
        let ChunkOpen::Codes(chunk) = open_chunk(&keys, *pointer, entry, framed).unwrap() else {
            panic!("the served chunk must open under its live key");
        };
        let brain_planner::executor::ChunkLevel::L1 { list } = *entry.level() else {
            panic!("the served base must contain only L1 chunks");
        };
        for row in 0..chunk.rows() {
            let memory = MemoryId::from_be_bytes(*chunk.key(row));
            assert_eq!(
                coded.insert(memory, list),
                None,
                "each memory must be coded once"
            );
        }
    }
    assert_eq!(coded.keys().copied().collect::<Vec<_>>(), memories);
    let (applied, placements) = publication_membership(published, memories);
    for (memory, placement) in memories.iter().zip(placements) {
        assert_eq!(
            (placement.list(), placement.placed_seq()),
            (coded[memory], sequence),
            "every memory's placement must belong to the served base"
        );
    }
    assert_eq!(
        applied, sequence,
        "the applied sequence must match the served manifest"
    );
}

fn assert_publication_retired(
    paths: &brain_storage::layout::SpacePaths,
    (sequence, pointers): &(u64, Vec<ChunkPointer>),
) {
    assert!(!paths.memory_ivf_manifest(*sequence).try_exists().unwrap());
    for pointer in pointers {
        assert!(!paths
            .memory_ivf_chunk_segment(pointer.segment())
            .try_exists()
            .unwrap());
    }
}

async fn publish_base_from_snapshot(
    published: &PublishedRead,
    calibration: IvfCalibration,
    sequence: u64,
    interruption: Option<PublicationInterruption>,
) -> (
    Vec<ChunkPointer>,
    Result<brain_planner::executor::DiskIvfView, brain_metadata::memory_ivf::MemoryIvfError>,
) {
    use brain_metadata::memory_ivf::interrupt_publication;
    use brain_metadata::tables::memory_ivf_list::erasure_epoch;
    use brain_planner::executor::{
        build_base, with_vector_snapshot_on, BaseRows, BuildError, DiskIvfView, VectorBudget,
    };
    use brain_storage::vector_index::{IndexBinding, VectorIndexStore};

    let read = published.read().unwrap();
    let writer = published.records().try_write(published.identity()).unwrap();
    brain_blocking::spawn(move || {
        let records = read.records();
        let keys = SpaceIvfKeys::new(read.keys(), records.identity());
        let budget = VectorBudget::new(u64::MAX);
        let snapshot = records.pin_snapshot().unwrap();
        let phase = snapshot.phase();
        let epoch = erasure_epoch(phase.transaction()).unwrap();
        let rows =
            with_vector_snapshot_on::<_, BuildError>(records, &phase, read.keys(), |snapshot| {
                BaseRows::read(snapshot, &budget, calibration)
            })
            .unwrap();
        let binding = IndexBinding::new(
            records.identity(),
            records.records_file_identity(),
            rows.model_fingerprint(),
        );
        let paths = records.frame_paths().unwrap();
        let mut store = VectorIndexStore::open_retaining_history(paths, binding).unwrap();
        let trained = rows.train().unwrap();
        let base =
            with_vector_snapshot_on::<_, BuildError>(records, &phase, read.keys(), |snapshot| {
                build_base(trained, snapshot, &mut store, &keys, sequence, calibration)
            })
            .unwrap();
        let (manifest, commit, _, _workspace) = base.into_parts();
        let staged_chunks = manifest.added().to_vec();
        let publish = || writer.publish_disk_ivf(&mut store, manifest, &commit, epoch);
        let result = match interruption {
            Some(point) => interrupt_publication(point, publish),
            None => publish(),
        };
        let view = result.map(|_| {
            DiskIvfView::load(
                store
                    .chain()
                    .unwrap()
                    .manifests()
                    .map(|manifest| (manifest.sequence(), manifest.as_bytes().to_vec()))
                    .collect(),
                &binding,
                &keys,
            )
            .unwrap()
        });
        (staged_chunks, view)
    })
    .await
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

#[test]
fn a_disk_ivf_build_started_before_erasure_cannot_publish() {
    use super::super::disk_ivf_build::{PublicationHook, PublicationPoint};
    use brain_metadata::tables::memory_ivf_list::{applied, erasure_epoch};

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (wal, drain) = channel_wal_sink();
        let (reached, prepared) = flume::bounded(1);
        let (resume, wait) = flume::bounded(1);
        let mut owner = SpaceOperations::new(
            fixture.stores.clone(),
            Some(Arc::clone(&fixture.keys)),
            wal,
            RedbCommittedWatermark::new(),
        )
        .unwrap()
        .with_vector_budget(u64::MAX);
        owner.disk_ivf_publication_hook = Some(PublicationHook::new(
            PublicationPoint::Prepared,
            reached,
            wait,
        ));
        let owner = Arc::new(owner);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        for slot in 1..=MEMORIES {
            encode_distinct(&fixture, &owner, &drain, slot).await;
        }
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let read = published.read().unwrap();
        let calibration = IvfCalibration::new(
            RecallTarget::new(0.95).unwrap(),
            NonZeroUsize::new(10).unwrap(),
        );
        owner.start_disk_ivf_build(key, published.vectors(), calibration);
        prepared.recv_async().await.unwrap();

        let erasure = super::subject_erase::sweep(
            &fixture,
            &owner,
            &drain,
            fixture.first,
            SUBJECT,
            MEMORIES + 1,
        )
        .await;
        assert_eq!(erasure.memories(), MEMORIES / 2);
        resume.send(()).unwrap();
        assert_eq!(
            settled(&owner, published.vectors()).await,
            DiskIvfState::Absent
        );
        let records = read.records();
        assert!(!records
            .frame_paths()
            .unwrap()
            .memory_ivf_manifest(1)
            .exists());
        let snapshot = records.pin_snapshot().unwrap();
        let phase = snapshot.phase();
        assert_eq!(applied(phase.transaction()).unwrap(), 0);
        assert_eq!(erasure_epoch(phase.transaction()).unwrap(), 1);
        drop(snapshot);

        owner.start_disk_ivf_build(key, published.vectors(), calibration);
        prepared.recv_async().await.unwrap();
        resume.send(()).unwrap();
        assert!(matches!(
            settled(&owner, published.vectors()).await,
            DiskIvfState::Ready { seq: 1, .. }
        ));
        let replacement = published.vectors().disk_ivf().pin().unwrap();
        assert_eq!(replacement.view().erasure_epoch(), 1);
        drop((replacement, read, published));
        owner.close().await;
    });
}

#[test]
fn a_vector_write_during_ivf_publication_is_committed_once_after_the_base() {
    use super::super::disk_ivf_build::{PublicationHook, PublicationPoint};
    use super::super::encode::EncodeWrite;
    use brain_metadata::tables::memory_ivf_list::applied;
    use brain_metadata::tables::memory_ivf_pending::PendingReader;

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (wal, drain) = channel_wal_sink();
        let (reached, publishing) = flume::bounded(1);
        let (resume, wait) = flume::bounded(1);
        let mut owner = SpaceOperations::new(
            fixture.stores.clone(),
            Some(Arc::clone(&fixture.keys)),
            wal,
            RedbCommittedWatermark::new(),
        )
        .unwrap()
        .with_vector_budget(u64::MAX);
        owner.disk_ivf_publication_hook = Some(PublicationHook::new(
            PublicationPoint::Publishing,
            reached,
            wait,
        ));
        let owner = Arc::new(owner);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        for slot in 1..=MEMORIES {
            encode_distinct(&fixture, &owner, &drain, slot).await;
        }
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let calibration = IvfCalibration::new(
            RecallTarget::new(0.95).unwrap(),
            NonZeroUsize::new(10).unwrap(),
        );
        owner.start_disk_ivf_build(key, published.vectors(), calibration);
        publishing.recv_async().await.unwrap();

        assert!(
            matches!(published.records().try_write(published.identity()), Err(error) if error.is_admission_busy())
        );
        let slot = MEMORIES + 1;
        let (_, intent) = vector_intent(&fixture, (slot, None), distinct_vector(slot));
        let (reply, response) = LaneReply::channel();
        let write = EncodeWrite::Intent {
            intent,
            subject: None,
            predecessor: None,
            pipelined: false,
        };
        let write = LaneJob::Write(WriteGroup::of(write.into_write(reply)));
        let queued = owner
            .enqueue(key, write, JobClass::Foreground, None)
            .await
            .unwrap();
        assert!(
            drain.is_empty(),
            "the queued write cannot reach WAL before publication releases the writer"
        );
        resume.send(()).unwrap();

        let message = drain.recv_async().await.unwrap();
        let read = published.read().unwrap();
        let check = |after_write| {
            read.records()
                .with_scoped_snapshot(
                    |error| panic!("snapshot: {error}"),
                    |txn, _| {
                        assert_eq!(applied(txn).unwrap(), 1);
                        for base_slot in 1..=MEMORIES {
                            assert_eq!(
                                placement(txn, fixture.memory(base_slot))
                                    .unwrap()
                                    .unwrap()
                                    .placed_seq(),
                                1
                            );
                        }
                        let pending = PendingReader::open(txn)
                            .unwrap()
                            .pending(1, None, 2)
                            .unwrap();
                        let ids = pending
                            .rows()
                            .iter()
                            .map(|row| row.memory())
                            .collect::<Vec<_>>();
                        if after_write {
                            assert_eq!(ids, [fixture.memory(slot)]);
                        } else {
                            assert!(ids.is_empty());
                        }
                        assert_eq!(pending.rows_left(), 0);
                        assert!(placement(txn, fixture.memory(slot)).unwrap().is_none());
                        Ok::<_, ()>(())
                    },
                )
                .unwrap();
        };
        check(false);
        assert_eq!(message.records.len(), 1);
        deliver(message, &owner, Lsn(slot));
        let _ = queued.answer(response).await.unwrap().unwrap();
        check(true);
        assert!(matches!(
            settled(&owner, published.vectors()).await,
            DiskIvfState::Ready {
                seq: 1,
                codes: MEMORIES,
                ..
            }
        ));
        drop((read, published));
        owner.close().await;
    });
}

#[test]
fn disk_ivf_replacement_keeps_the_predecessor_until_its_last_pin() {
    use super::super::disk_ivf_build::{PublicationHook, PublicationPoint};
    use brain_metadata::tables::memory_ivf_list::applied;

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (wal, drain) = channel_wal_sink();
        let (reached, retiring) = flume::bounded(1);
        let (resume, wait) = flume::bounded(1);
        let mut owner = SpaceOperations::new(
            fixture.stores.clone(),
            Some(Arc::clone(&fixture.keys)),
            wal,
            RedbCommittedWatermark::new(),
        )
        .unwrap()
        .with_vector_budget(u64::MAX);
        owner.disk_ivf_publication_hook = Some(PublicationHook::new(
            PublicationPoint::Retiring,
            reached,
            wait,
        ));
        let owner = Arc::new(owner);
        for slot in 1..=MEMORIES {
            encode_distinct(&fixture, &owner, &drain, slot).await;
        }
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let calibration = IvfCalibration::new(
            RecallTarget::new(0.95).unwrap(),
            NonZeroUsize::new(10).unwrap(),
        );
        owner.start_disk_ivf_build(key, published.vectors(), calibration);
        assert!(matches!(
            settled(&owner, published.vectors()).await,
            DiskIvfState::Ready { .. }
        ));
        let old = published.vectors().disk_ivf().pin().unwrap();
        let read = published.read().unwrap();
        let paths = read.records().frame_paths().unwrap();
        let erased = old
            .directory()
            .iter()
            .find(|(_, entry)| entry.domain() == KeyDomain::Subject(SUBJECT))
            .unwrap()
            .0;
        let old_manifest = paths.memory_ivf_manifest(old.sequence());
        let old_segment = paths.memory_ivf_chunk_segment(erased.segment());
        super::subject_erase::sweep(
            &fixture,
            &owner,
            &drain,
            fixture.first,
            SUBJECT,
            MEMORIES + 1,
        )
        .await;
        let identity = fixture.first;
        let (done, answer) = flume::bounded(1);
        let task = glommio::spawn_local({
            let owner = Arc::clone(&owner);
            async move {
                done.send(owner.retire_disk_ivf_erasure(key, identity).await)
                    .unwrap();
            }
        });
        retiring.recv_async().await.unwrap();
        let new = published.vectors().disk_ivf().pin().unwrap();
        assert!(new.sequence() > old.sequence());
        assert_eq!(new.erasure_epoch(), 1);
        assert_eq!(new.codes(), MEMORIES / 2);
        let snapshot = read.records().pin_snapshot().unwrap();
        assert_eq!(
            applied(snapshot.phase().transaction()).unwrap(),
            new.sequence()
        );
        assert!(old_manifest.exists() && old_segment.exists());
        resume.send(()).unwrap();
        // The publisher is now waiting for this pin, with no write permit held.
        let finished = futures_lite::future::or(
            async {
                let _ = answer.recv_async().await.unwrap();
                true
            },
            async {
                glommio::timer::sleep(Duration::from_millis(100)).await;
                false
            },
        )
        .await;
        assert!(!finished, "a live predecessor pin must delay retirement");
        assert!(old_manifest.exists() && old_segment.exists());
        assert!(published.records().try_write(published.identity()).is_ok());
        drop(old);
        assert_eq!(answer.recv_async().await.unwrap().unwrap(), 1);
        assert!(!old_manifest.exists() && !old_segment.exists());
        task.await;
        drop((new, snapshot, read, published));
        owner.close().await;
    });
}

#[test]
fn disk_ivf_erasure_replies_only_after_durable_retirement() {
    use super::super::disk_ivf_build::{PublicationHook, PublicationPoint};
    use brain_metadata::GenerationSubjectErased;

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (wal, drain) = channel_wal_sink();
        let (reached, retirement_synced) = flume::bounded(1);
        let (resume, wait) = flume::bounded(1);
        let mut owner = SpaceOperations::new(
            fixture.stores.clone(),
            Some(Arc::clone(&fixture.keys)),
            wal,
            RedbCommittedWatermark::new(),
        )
        .unwrap()
        .with_vector_budget(u64::MAX);
        owner.disk_ivf_publication_hook = Some(PublicationHook::new(
            PublicationPoint::RetirementSynced,
            reached,
            wait,
        ));
        let owner = Arc::new(owner);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let namespace = fixture.namespace;
        let identity = fixture.first;
        for slot in 1..=MEMORIES {
            encode_distinct(&fixture, &owner, &drain, slot).await;
        }
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        owner.start_disk_ivf_build(key, published.vectors(), erasure_calibration());
        assert!(matches!(
            settled(&owner, published.vectors()).await,
            DiskIvfState::Ready { .. }
        ));
        let paths = published.read().unwrap().records().frame_paths().unwrap();
        let old_segments: Vec<_> = {
            let old = published.vectors().disk_ivf().pin().unwrap();
            old.directory()
                .iter()
                .filter(|(_, entry)| entry.domain() == KeyDomain::Subject(SUBJECT))
                .map(|(pointer, _)| paths.memory_ivf_chunk_segment(pointer.segment()))
                .collect()
        };
        let lsn = MEMORIES + 1;
        let (done, answer) = flume::bounded(1);
        let task = glommio::spawn_local({
            let owner = Arc::clone(&owner);
            async move {
                let result = owner
                    .erase_space_subject(
                        namespace,
                        identity.space(),
                        SUBJECT,
                        RequestId::from([lsn as u8; 16]),
                    )
                    .await;
                done.send(result).unwrap();
            }
        });
        super::subject_erase::finish_erase_wal(&fixture, &owner, &drain, identity, SUBJECT, lsn)
            .await;
        retirement_synced.recv_async().await.unwrap();
        assert!(answer.is_empty());
        assert!(!paths.memory_ivf_manifest(1).exists());
        assert!(old_segments.iter().all(|segment| !segment.exists()));
        let read = published.read().unwrap();
        let check_epoch = || {
            let pinned = read.records().pin_snapshot().unwrap();
            GenerationSubjectErased::ivf_retired_epoch(pinned.phase().transaction()).unwrap()
        };
        assert_eq!(check_epoch(), 0);
        resume.send(()).unwrap();
        assert!(matches!(
            answer.recv_async().await.unwrap().unwrap(),
            SpaceSubjectEraseOutcome::Erased(erasure) if erasure.memories() == MEMORIES / 2
        ));
        assert_eq!(check_epoch(), 1);
        drop((read, published));
        task.await;
        owner.close().await;
    });
}

/// The IVF retirement completes an operator's erasure: with the lane's
/// background seat held and its waiting line full of derivation work, the
/// retirement is still admitted and answered, never refused as a full queue.
#[test]
fn disk_ivf_erasure_retires_while_derivation_work_fills_the_background_line() {
    use brain_metadata::GenerationSubjectErased;
    use brain_ops::error::BackpressureCause;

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
        owner.start_disk_ivf_build(key, published.vectors(), erasure_calibration());
        assert!(matches!(
            settled(&owner, published.vectors()).await,
            DiskIvfState::Ready { .. }
        ));
        super::subject_erase::sweep(
            &fixture,
            &owner,
            &drain,
            fixture.first,
            SUBJECT,
            MEMORIES + 1,
        )
        .await;
        let slot = owner.registry.slot(key).expect("the space is resident");
        let mut line = Vec::new();
        let held = loop {
            match slot.lane().request_background_seat() {
                Ok(request) => line.push(request),
                Err(full) => break full,
            }
        };
        assert_eq!(
            held.cause(),
            BackpressureCause::QueueFull,
            "the background seat is held and its line is full"
        );
        let epoch = owner
            .retire_disk_ivf_erasure(key, fixture.first)
            .await
            .expect("the retirement is admitted while the background line is full");
        assert_eq!(epoch, 1);
        let read = published.read().unwrap();
        let pinned = read.records().pin_snapshot().unwrap();
        assert_eq!(
            GenerationSubjectErased::ivf_retired_epoch(pinned.phase().transaction()).unwrap(),
            1
        );
        drop((pinned, read, line, slot, published));
        owner.close().await;
    });
}

#[test]
fn disk_ivf_erasure_recovery_finishes_a_published_replacement_after_interruption() {
    use brain_metadata::tables::memory_ivf_list::{applied, pending_erasure_lists};
    use brain_metadata::GenerationSubjectErased;
    use brain_planner::executor::{with_vector_snapshot_on, BuildError};
    use brain_storage::vector_index::VectorIndexStore;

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
        owner.start_disk_ivf_build(key, published.vectors(), erasure_calibration());
        assert!(matches!(
            settled(&owner, published.vectors()).await,
            DiskIvfState::Ready { .. }
        ));
        super::subject_erase::sweep(
            &fixture,
            &owner,
            &drain,
            fixture.first,
            SUBJECT,
            MEMORIES + 1,
        )
        .await;
        let old = published.vectors().disk_ivf().pin().unwrap();
        let read = published.read().unwrap();
        let (paths, binding, new_sequence) = brain_blocking::spawn(move || {
            let records = read.records();
            let paths = records.frame_paths().unwrap();
            let binding = *old.binding();
            let snapshot = records.pin_snapshot().unwrap();
            let phase = snapshot.phase();
            let keys = SpaceIvfKeys::new(read.keys(), records.identity());
            let mut store =
                VectorIndexStore::open_retaining_history(paths.clone(), binding).unwrap();
            let budget = brain_planner::executor::VectorBudget::new(u64::MAX);
            let staged = with_vector_snapshot_on::<_, BuildError>(
                records,
                &phase,
                read.keys(),
                |snapshot| snapshot.stage_erasure_recentre(&old, &mut store, &keys, &budget),
            )
            .unwrap()
            .unwrap();
            let (manifest, _, _) = staged.into_parts();
            let sequence = manifest.sequence();
            store.publish_retaining_history(manifest).unwrap();
            assert_eq!(applied(phase.transaction()).unwrap(), old.sequence());
            (paths, binding, sequence)
        })
        .await;
        assert!(paths.memory_ivf_manifest(1).exists());
        drop(published);
        owner.close().await;

        brain_blocking::spawn(move || {
            let control = fixture.stores.get(fixture.namespace).unwrap();
            let (_, mut keystore, ring) = fixture
                .keys
                .open_generation_custody_existing(&fixture.paths)
                .unwrap()
                .into_parts();
            let selected = select_active_space(
                &control,
                fixture.stores.catalog(),
                fixture.namespace,
                fixture.first.space(),
                &mut keystore,
                &ring,
                NonZeroU64::MIN,
            )
            .unwrap();
            let PlacementState::Active(active) = selected.placement().state() else {
                panic!("active generation");
            };
            let root_binding = GenerationBindingId::from_bytes(active.key_binding()).unwrap();
            let (db, pin) = selected.pin().unwrap().open_clean_pinned(CACHE).unwrap();
            let paths = pin.generation().frame_paths().unwrap();
            let root = GenerationRootKeys::new(fixture.first, &mut keystore, &ring).unwrap();
            let keys = root.entity_keys(root_binding).unwrap();
            for _ in 0..2 {
                SpaceOperations::resume_disk_ivf_erasure(&db, &pin, fixture.namespace, &keys)
                    .unwrap();
            }
            let txn = db.read_txn().unwrap();
            assert_eq!(GenerationSubjectErased::ivf_retired_epoch(&txn).unwrap(), 1);
            assert_eq!(applied(&txn).unwrap(), new_sequence);
            assert!(pending_erasure_lists(&txn, None, 1).unwrap().is_empty());
            assert!(!paths.memory_ivf_manifest(1).exists());
            let store = VectorIndexStore::open_retaining_history(paths, binding).unwrap();
            let view = brain_planner::executor::DiskIvfView::load(
                store
                    .chain()
                    .unwrap()
                    .manifests()
                    .map(|manifest| (manifest.sequence(), manifest.as_bytes().to_vec()))
                    .collect(),
                &binding,
                &SpaceIvfKeys::new(&keys, fixture.first),
            )
            .unwrap();
            assert_eq!(view.codes(), MEMORIES / 2);
            assert!(view
                .directory()
                .iter()
                .all(|(_, entry)| entry.domain() == KeyDomain::Space));
        })
        .await;
    });
}

fn erasure_calibration() -> IvfCalibration {
    IvfCalibration::new(
        RecallTarget::new(0.95).unwrap(),
        NonZeroUsize::new(10).unwrap(),
    )
}
