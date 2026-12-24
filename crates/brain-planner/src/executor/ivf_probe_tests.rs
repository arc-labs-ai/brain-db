use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

use brain_core::{SpaceId, SubjectId};
use brain_index::ivf::chunk::{self, ChunkRow};
use brain_index::rabitq::{CodeBits, RabitqEncoder};
use brain_metadata::SealedUnder;
use brain_storage::frames::FRAME_NONCE_BYTES;
use brain_storage::layout::SpacePaths;
use brain_storage::namespace_catalog::NamespaceUuid;
use brain_storage::vector_index::{ChunkSegmentWriter, IndexBinding, Manifest, ManifestDraft};
use brain_storage::{GenerationFileIdentity, SpaceIdentity};
use uuid::Uuid;

use super::*;
use crate::executor::resident_space_vectors::{
    Calibration, ChunkOpenRefused, KeyDomain, L0Range, ListRow, ManifestOpenRefused,
    ManifestOpener, ManifestPayload, ResidentSpaceVectors,
};
use crate::executor::VectorAccessCosts;
use crate::query::{AnnState, ByteCost, IvfCosts};

const SHARE: Duration = Duration::from_secs(1);

struct Plaintext;

impl ManifestOpener for Plaintext {
    fn open(&self, manifest: &Manifest) -> Result<Vec<u8>, ManifestOpenRefused> {
        Ok(manifest.sealed_payload().to_vec())
    }
}

#[derive(Default)]
struct Keys {
    erased: Option<KeyDomain>,
    refused: bool,
    opens: Cell<usize>,
}

impl ChunkKeys for Keys {
    fn state(&self, domain: KeyDomain) -> SubjectKeyState {
        if self.erased == Some(domain) {
            SubjectKeyState::Erased
        } else {
            SubjectKeyState::Live
        }
    }

    fn open(
        &self,
        _: KeyDomain,
        _: ChunkPointer,
        sealed: &[u8],
    ) -> Result<Vec<u8>, ChunkOpenRefused> {
        self.opens.set(self.opens.get() + 1);
        if self.refused {
            Err(ChunkOpenRefused::Unreadable)
        } else {
            Ok(sealed.to_vec())
        }
    }
}

struct Row {
    vector: [f32; VECTOR_DIM],
    list: usize,
}

struct Rows {
    vectors: BTreeMap<MemoryId, Row>,
    missing: Option<MemoryId>,
    located: Cell<usize>,
    opened: RefCell<Vec<MemoryId>>,
}

impl RerankRows for Rows {
    fn locate(&self, memory: MemoryId) -> Result<Option<RowRead>, RowRefused> {
        self.located.set(self.located.get() + 1);
        if self.missing == Some(memory) || !self.vectors.contains_key(&memory) {
            return Ok(None);
        }
        // Reverse placement order so sorting by row offset differs from sorting by memory id.
        let bytes = size_of::<MemoryId>();
        let offset = (self.vectors.len() as u64 - memory.slot()) * bytes as u64;
        let extent = Extent::new(offset, NonZeroUsize::new(bytes).unwrap()).unwrap();
        let pointer = VectorPointer::new(1, offset, 0, SealedUnder::Space).unwrap();
        Ok(Some(RowRead::new(memory, pointer, extent)))
    }

    fn open(
        &self,
        read: &RowRead,
        page: &[u8],
        out: &mut [f32; VECTOR_DIM],
    ) -> Result<(), RowRefused> {
        let found = MemoryId::from_be_bytes(page.try_into().unwrap());
        if found != read.memory() {
            return Err(RowRefused::IdMismatch {
                expected: read.memory(),
                found,
            });
        }
        self.opened.borrow_mut().push(found);
        *out = self.vectors[&found].vector;
        Ok(())
    }
}

struct Fixture {
    identity: SpaceIdentity,
    view: Arc<DiskIvfView>,
    query: [f32; VECTOR_DIM],
    centroids: [[f32; VECTOR_DIM]; 3],
    frames: BTreeMap<ChunkPointer, Vec<u8>>,
    rows: Rows,
    budget: Arc<VectorBudget>,
    erased_domain: KeyDomain,
}

impl Fixture {
    fn new() -> Self {
        let rotation = Rotation::from_seed(31);
        let bits = CodeBits::new(1).unwrap();
        let encoder = RabitqEncoder::new(rotation, bits);
        let mut query = [0.0; VECTOR_DIM];
        query[0] = 1.0;

        // The farther selected centroid gives the nearest rows nonzero ε₀ widths.
        // Rows against the query centroid have zero residual-query width.
        let centroids = [[0.0; VECTOR_DIM], query, [-1.0; VECTOR_DIM]];
        let centers = centroids
            .each_ref()
            .map(|center| RotatedCentroid::new(encoder.rotation(), center).unwrap());
        let rabitq = RabitqQuery::new(&query, encoder.rotation()).unwrap();
        let near_query = ListQuery::new(&rabitq, &centers[0]).unwrap();
        let mut vectors = BTreeMap::new();
        let mut slot = 0;
        let mut add = |vector, list| {
            let memory = MemoryId::pack(0x0102_0304, slot, 0x0506_0708);
            slot += 1;
            let code = encoder.encode(&vector, &centers[list]).unwrap();
            vectors.insert(memory, Row { vector, list });
            ChunkRow {
                key: memory.to_be_bytes(),
                code,
            }
        };

        let mut near = Vec::new();
        for lane in 1..=2 {
            let mut vector = query;
            vector[lane] = lane as f32 / VECTOR_DIM as f32;
            near.push(add(vector, 0));
        }
        let test_chunk = DecodedChunk::from_plaintext(chunk::encode(bits, &near).unwrap()).unwrap();
        let min_upper = (0..near.len())
            .map(|i| near_query.score(&test_chunk.code(i)).upper)
            .fold(f32::INFINITY, f32::min);
        let mut far = Vec::new();
        for lane in 3..=6 {
            let mut vector = query;
            vector[lane] = (min_upper * lane as f32 / 8.0).sqrt();
            far.push(add(vector, 1));
        }
        let outside_l1 = add(query, 2);
        let outside_l0 = add(query, 2);

        let erased_domain = KeyDomain::Subject(SubjectId::from_bytes([7; 16]));
        let mut layout = vec![
            (
                ChunkEntry::new(KeyDomain::Space, ChunkLevel::L1 { list: 2 }, 1).unwrap(),
                vec![outside_l1],
            ),
            (
                ChunkEntry::new(erased_domain, ChunkLevel::L1 { list: 0 }, 1).unwrap(),
                vec![near.remove(0)],
            ),
        ];
        let l0 = vec![near.remove(0), far.remove(0), outside_l0];
        layout.push((
            ChunkEntry::new(
                KeyDomain::Space,
                ChunkLevel::L0(
                    (0..3)
                        .map(|list| L0Range {
                            list,
                            first_code: list,
                            codes: 1,
                        })
                        .collect(),
                ),
                l0.len() as u32,
            )
            .unwrap(),
            l0,
        ));
        layout.push((
            ChunkEntry::new(
                KeyDomain::Space,
                ChunkLevel::L1 { list: 1 },
                far.len() as u32,
            )
            .unwrap(),
            far,
        ));

        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId(Uuid::new_v4()),
            Uuid::new_v4(),
        )
        .unwrap();
        let binding = IndexBinding::new(identity, GenerationFileIdentity::mint(), [0; 16]);
        let dir = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(dir.path(), identity.space());
        paths.ensure_dirs().unwrap();
        std::fs::create_dir_all(paths.memory_ivf_chunks()).unwrap();
        let mut writer = ChunkSegmentWriter::create(&paths, identity.space(), 2).unwrap();

        let mut entries = Vec::new();
        let mut pointers = Vec::new();
        for (entry, codes) in layout {
            let plaintext = chunk::encode(bits, &codes).unwrap();
            pointers.push(writer.append(&[0; FRAME_NONCE_BYTES], &plaintext).unwrap());
            entries.push(entry);
        }
        writer.sync().unwrap();
        let segment = std::fs::read(paths.memory_ivf_chunk_segment(writer.sequence())).unwrap();
        let frames = pointers
            .iter()
            .copied()
            .map(|pointer| {
                let bytes = &segment[pointer.offset() as usize..pointer.end().unwrap() as usize];
                (pointer, bytes.to_vec())
            })
            .collect();

        let lists = centroids
            .iter()
            .enumerate()
            .map(|(list, &centroid)| {
                let codes = entries
                    .iter()
                    .map(|entry| match entry.level() {
                        ChunkLevel::L1 { list: id } if *id as usize == list => {
                            u64::from(entry.codes())
                        }
                        ChunkLevel::L0(ranges) => ranges
                            .iter()
                            .filter(|range| range.list as usize == list)
                            .map(|range| u64::from(range.codes))
                            .sum(),
                        _ => 0,
                    })
                    .sum();
                ListRow::new(centroid, VECTOR_DIM as f32, codes, 0).unwrap()
            })
            .collect();
        let payload = ManifestPayload::Base {
            erasure_epoch: 1,
            rotation_seed: encoder.rotation().seed(),
            lists,
            calibration: Calibration::default(),
            chunks: entries,
        };
        let manifest = ManifestDraft::base(1, binding, pointers)
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], &payload.encode().unwrap())
            .unwrap();
        let view = DiskIvfView::load(
            vec![(manifest.sequence(), manifest.as_bytes().to_vec())],
            &binding,
            &Plaintext,
        )
        .unwrap();

        let budget = VectorBudget::new(segment.len() as u64);
        Self {
            identity,
            view: Arc::new(view),
            query,
            centroids,
            frames,
            rows: Rows {
                vectors,
                missing: None,
                located: Cell::new(0),
                opened: RefCell::new(Vec::new()),
            },
            budget,
            erased_domain,
        }
    }

    fn plan(&self) -> Planned {
        Planned::new(
            Arc::clone(&self.view),
            self.query,
            NonZeroUsize::new(2).unwrap(),
            NonZeroUsize::new(2).unwrap(),
            SHARE,
            &self.budget,
        )
        .unwrap()
    }

    fn chunk_pages(&self, planned: &Planned) -> Vec<&[u8]> {
        planned
            .chunk_reads()
            .iter()
            .map(|read| self.frames[&read.pointer()].as_slice())
            .collect()
    }

    fn lists(&self, planned: Planned, keys: &Keys) -> ListsRead {
        let pages = self.chunk_pages(&planned);
        let ListStep::ListsRead(lists) = planned
            .read_lists(&pages, keys, &self.rows, &self.budget, timing())
            .unwrap()
        else {
            panic!("round one should finish within the share");
        };
        lists
    }

    fn exact_top(
        &self,
        keys: impl IntoIterator<Item = MemoryId>,
        k: usize,
    ) -> Vec<(MemoryId, f32)> {
        let mut exact: Vec<_> = keys
            .into_iter()
            .map(|memory| {
                (
                    memory,
                    squared_distance(&self.query, &self.rows.vectors[&memory].vector),
                )
            })
            .collect();
        exact.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        exact.truncate(k);
        exact
    }

    fn tail_lower(&self, memory: MemoryId) -> f32 {
        let row = &self.rows.vectors[&memory];
        let encoder = RabitqEncoder::new(
            Rotation::from_seed(self.view.rotation_seed()),
            CodeBits::new(1).unwrap(),
        );
        let centroid = RotatedCentroid::new(encoder.rotation(), &self.centroids[row.list]).unwrap();
        let code = encoder.encode(&row.vector, &centroid).unwrap();
        let plaintext = chunk::encode(
            encoder.bits(),
            &[ChunkRow {
                key: memory.to_be_bytes(),
                code,
            }],
        )
        .unwrap();
        let chunk = DecodedChunk::from_plaintext(plaintext).unwrap();
        let query = RabitqQuery::new(&self.query, encoder.rotation()).unwrap();
        let list = ListQuery::new(&query, &centroid).unwrap();
        tail_lower(list.score(&chunk.code(0)))
    }
}

fn timing() -> RoundTiming {
    RoundTiming::new(
        Duration::ZERO,
        Duration::from_micros(7),
        Some(Duration::from_micros(11)),
    )
}

fn row_pages(lists: &ListsRead) -> Vec<[u8; 16]> {
    lists
        .row_reads()
        .iter()
        .map(|read| read.memory().to_be_bytes())
        .collect()
}

fn rescore(
    lists: ListsRead,
    admitted: &[MemoryId],
    rows: &Rows,
) -> (Vec<(MemoryId, f32)>, ProbeOutcome) {
    let pages = row_pages(&lists);
    let pages: Vec<_> = pages.iter().map(<[_; 16]>::as_slice).collect();
    let (candidates, outcome) = lists
        .read_rows(
            &pages,
            admitted,
            Some(Duration::from_micros(60)),
            rows,
            timing(),
        )
        .unwrap()
        .finish()
        .into_parts();
    let ProbeCandidates::Exact(candidates) = candidates else {
        panic!("round two should finish within the share");
    };
    (candidates, outcome)
}

#[test]
fn a_disk_probe_past_its_share_answers_semantic_partial() {
    fn send<T: Send>() {}
    send::<Planned>();
    send::<ListsRead>();
    send::<RowsRead>();
    send::<Done>();

    let fixture = Fixture::new();
    let keys = Keys::default();
    let expired = RoundTiming::new(SHARE + Duration::from_nanos(1), Duration::ZERO, None);
    let planned = fixture.plan();
    let pages = fixture.chunk_pages(&planned);
    let ListStep::Done(done) = planned
        .read_lists(&pages, &keys, &fixture.rows, &fixture.budget, expired)
        .unwrap()
    else {
        panic!("an expired round must finish the probe");
    };
    let (candidates, outcome) = done.into_parts();
    assert!(matches!(candidates, ProbeCandidates::Exact(rows) if rows.is_empty()));
    assert!(!outcome.complete());
    assert_eq!(outcome.lists_probed(), 0);
    assert_eq!(outcome.codes_scored(), 0);
    assert_eq!(keys.opens.get(), 0);
    assert_eq!(fixture.rows.located.get(), 0);

    let lists = fixture.lists(fixture.plan(), &keys);
    let mut estimates: Vec<_> = lists
        .candidates
        .iter()
        .map(|candidate| (candidate.memory, candidate.estimate))
        .collect();
    estimates.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    estimates.truncate(lists.k.get());
    let pages = row_pages(&lists);
    let pages: Vec<_> = pages.iter().map(<[_; 16]>::as_slice).collect();
    let (candidates, outcome) = lists
        .read_rows(&pages, &[], None, &fixture.rows, expired)
        .unwrap()
        .finish()
        .into_parts();
    assert!(
        matches!(candidates, ProbeCandidates::EstimatedNeedsSnapshotCheck(rows) if rows == estimates)
    );
    assert!(!outcome.complete());
    assert_eq!(outcome.rows_reranked(), pages.len());
    assert_eq!(outcome.rows_opened(), 0);
    assert!(fixture.rows.opened.borrow().is_empty());
    assert_eq!(outcome.samples().record_row(), None);
    assert_eq!(outcome.samples().row_random(), None);
}

#[test]
fn rescoring_stops_at_the_first_lower_bound_past_the_kth_distance() {
    let fixture = Fixture::new();
    let lists = fixture.lists(fixture.plan(), &Keys::default());
    let k = lists.k.get();
    let admitted = lists.record_keys();
    assert!(admitted.len() > k);
    let (top, outcome) = rescore(lists, &admitted, &fixture.rows);
    assert!(outcome.rows_opened() < outcome.rows_reranked());
    assert_eq!(top, fixture.exact_top(admitted.iter().copied(), k));
    let kth = top.last().unwrap().1;
    let opened = fixture.rows.opened.borrow();
    for memory in admitted
        .iter()
        .copied()
        .filter(|memory| !opened.contains(memory))
    {
        assert!(fixture.tail_lower(memory) > kth);
    }
}

#[test]
fn a_wider_interval_later_in_epsilon_zero_order_can_still_improve_top_k() {
    let fixture = Fixture::new();
    let keys: Vec<_> = fixture.rows.vectors.keys().copied().collect();
    let first = keys[2];
    let middle = keys[3];
    let closest = keys[0];
    let scale = fixture.exact_top([first], 1)[0].1;
    let first_bounds = DistanceBounds {
        lower: 0.0,
        estimate: scale,
        upper: scale * 5.0,
    };
    let middle_bounds = DistanceBounds {
        lower: scale * 2.5,
        estimate: scale * 3.0,
        upper: scale * 3.5,
    };
    let closest_bounds = DistanceBounds {
        lower: scale * 3.0,
        estimate: scale * 10.0,
        upper: scale * 17.0,
    };
    assert!(tail_lower(middle_bounds) > scale);
    assert!(tail_lower(closest_bounds) < scale);
    let mut rerank = RerankSet::new(NonZeroUsize::MIN);
    rerank.push(first_bounds, first);
    rerank.push(middle_bounds, middle);
    rerank.push(closest_bounds, closest);
    let lists = ListsRead::locate(
        Box::new(fixture.query),
        NonZeroUsize::MIN,
        SHARE,
        ProbeOutcome::default(),
        rerank.finish(),
        &fixture.rows,
    )
    .unwrap();
    let admitted = lists.record_keys();
    let (top, _) = rescore(lists, &admitted, &fixture.rows);
    assert_eq!(top, fixture.exact_top(admitted.iter().copied(), 1));
    assert_eq!(&*fixture.rows.opened.borrow(), &[first, middle, closest]);
}

#[test]
fn a_disk_view_probe_matches_brute_force_over_the_probed_lists() {
    let fixture = Fixture::new();
    let planned = fixture.plan();
    assert_eq!(planned.chunk_reads().len(), 3);
    assert!(planned
        .chunk_reads()
        .is_sorted_by_key(|read| read.pointer()));
    let lists = fixture.lists(planned, &Keys::default());
    let admitted = lists.record_keys();
    let (top, outcome) = rescore(lists, &admitted, &fixture.rows);
    let probed = fixture
        .rows
        .vectors
        .iter()
        .filter_map(|(&key, row)| (row.list < 2).then_some(key));
    assert_eq!(top, fixture.exact_top(probed, 2));
    assert!(outcome.complete());
    assert_eq!(outcome.planned_lists(), 2);
    assert_eq!(outcome.lists_probed(), 2);
    assert_eq!(outcome.chunks_read(), 3);
    assert_eq!(outcome.codes_scored(), 6);
    assert!(outcome.chunk_bytes_read() > 0);
    assert_eq!(
        outcome.row_bytes_read(),
        outcome.rows_reranked() as u64 * 16
    );
}

#[test]
fn an_erased_chunk_is_counted_and_a_live_seal_refusal_is_typed() {
    let fixture = Fixture::new();
    let refused = Keys {
        refused: true,
        ..Keys::default()
    };
    let plan = fixture.plan();
    let pages = fixture.chunk_pages(&plan);
    let bad_chunk = plan.chunk_reads()[0].pointer();
    assert!(matches!(
        plan.read_lists(&pages, &refused, &fixture.rows, &fixture.budget, timing()),
        Err(ProbeError::IndexCorrupt(IndexCorrupt {
            segment, offset, cause: CorruptCause::UnreadableUnderLiveKey,
        })) if segment == bad_chunk.segment() && offset == bad_chunk.offset()
    ));

    let keys = Keys {
        erased: Some(fixture.erased_domain),
        ..Keys::default()
    };
    let lists = fixture.lists(fixture.plan(), &keys);
    assert_eq!(lists.outcome.chunks_erased(), 1);
    assert_eq!(lists.outcome.codes_scored(), 5);
    assert_eq!(keys.opens.get(), 2);
}

#[test]
fn cached_chunks_need_no_second_read_and_still_respect_key_erasure() {
    let fixture = Fixture::new();
    let keys = Keys::default();
    let cold = fixture.lists(fixture.plan(), &keys);
    let plan = fixture.plan();
    assert!(plan.chunk_reads().is_empty());
    let warm = fixture.lists(plan, &keys);
    assert_eq!(keys.opens.get(), 3);
    assert_eq!(warm.outcome.chunks_from_cache(), 3);
    assert_eq!(warm.outcome.chunks_read(), 0);
    assert_eq!(warm.record_keys(), cold.record_keys());
    assert!(warm.outcome.samples().chunk_byte_cached().is_some());
    assert_eq!(warm.outcome.samples().chunk_byte_cold(), None);

    let keys = Keys {
        erased: Some(fixture.erased_domain),
        ..Keys::default()
    };
    let erased = fixture.lists(fixture.plan(), &keys);
    assert_eq!(keys.opens.get(), 0);
    assert_eq!(erased.outcome.chunks_erased(), 1);
    assert_eq!(erased.outcome.codes_scored(), 5);
}

#[test]
fn records_are_read_by_key_rows_by_extent_and_only_admitted_rows_surface() {
    let mut fixture = Fixture::new();
    let mut keys = fixture.rows.vectors.keys().copied();
    let refused = keys.next().unwrap();
    fixture.rows.missing = keys.nth(2);
    let lists = fixture.lists(fixture.plan(), &Keys::default());
    assert_eq!(lists.outcome.rows_missing(), 1);
    assert!(lists.record_keys().is_sorted_by(|left, right| left < right));
    assert!(lists
        .row_reads()
        .is_sorted_by_key(|read| (read.pointer().segment, read.extent().offset())));
    let mut row_keys: Vec<_> = lists.row_reads().iter().map(|read| read.memory()).collect();
    assert!(row_keys.is_sorted_by(|left, right| left > right));
    row_keys.sort_unstable();
    assert_eq!(lists.record_keys().as_ref(), row_keys);

    let admitted: Vec<_> = row_keys
        .into_iter()
        .filter(|&memory| memory != refused)
        .collect();
    let (top, outcome) = rescore(lists, &admitted, &fixture.rows);
    assert_eq!(outcome.rows_located(), admitted.len() + 1);
    assert_eq!(top, fixture.exact_top(admitted, 2));
    assert!(!fixture.rows.opened.borrow().contains(&refused));
}

#[test]
fn mismatched_batches_and_row_ids_are_refused() {
    let fixture = Fixture::new();
    let keys = Keys::default();
    assert!(matches!(
        fixture
            .plan()
            .read_lists(&[], &keys, &fixture.rows, &fixture.budget, timing()),
        Err(ProbeError::ChunkReadCount {
            expected: 3,
            actual: 0
        })
    ));
    assert!(matches!(
        fixture
            .lists(fixture.plan(), &keys)
            .read_rows(&[], &[], None, &fixture.rows, timing()),
        Err(ProbeError::RowReadCount { actual: 0, .. })
    ));
    let lists = fixture.lists(fixture.plan(), &keys);
    let mut pages = row_pages(&lists);
    pages.reverse();
    let pages: Vec<_> = pages.iter().map(<[_; 16]>::as_slice).collect();
    let admitted = lists.record_keys();
    assert!(matches!(
        lists.read_rows(&pages, &admitted, None, &fixture.rows, timing()),
        Err(ProbeError::Row {
            source: RowRefused::IdMismatch { .. },
            ..
        })
    ));
}

#[test]
fn a_probe_without_work_produces_no_cost_sample() {
    let fixture = Fixture::new();
    let short = RoundTiming::new(Duration::ZERO, Duration::ZERO, None);
    let binding = IndexBinding::new(fixture.identity, GenerationFileIdentity::mint(), [0; 16]);
    let payload = ManifestPayload::Base {
        erasure_epoch: fixture.view.erasure_epoch(),
        rotation_seed: fixture.view.rotation_seed(),
        lists: Vec::new(),
        calibration: Calibration::default(),
        chunks: Vec::new(),
    };
    let manifest = ManifestDraft::base(1, binding, Vec::new())
        .unwrap()
        .finish(&[0; FRAME_NONCE_BYTES], &payload.encode().unwrap())
        .unwrap();
    let view = DiskIvfView::load(
        vec![(manifest.sequence(), manifest.as_bytes().to_vec())],
        &binding,
        &Plaintext,
    )
    .unwrap();
    let planned = Planned::new(
        Arc::new(view),
        fixture.query,
        NonZeroUsize::MIN,
        NonZeroUsize::MIN,
        SHARE,
        &fixture.budget,
    )
    .unwrap();
    assert!(planned.chunk_reads().is_empty());
    let ListStep::ListsRead(lists) = planned
        .read_lists(&[], &Keys::default(), &fixture.rows, &fixture.budget, short)
        .unwrap()
    else {
        panic!("an empty view should produce empty row requests");
    };
    assert!(lists.row_reads().is_empty());
    let (_, outcome) = lists
        .read_rows(
            &[],
            &[],
            Some(Duration::from_millis(1)),
            &fixture.rows,
            short,
        )
        .unwrap()
        .finish()
        .into_parts();
    let samples = outcome.samples();
    assert_eq!(samples.io_round(), [None, None]);
    assert_eq!(samples.chunk_byte_cached(), None);
    assert_eq!(samples.chunk_byte_cold(), None);
    assert_eq!(samples.seal_open(), None);
    assert_eq!(samples.code_score(), None);
    assert_eq!(samples.row_random(), None);
    assert_eq!(samples.record_row(), None);
    assert_eq!(picoseconds_per_byte(Duration::from_nanos(1), 8), Some(125));
}

#[test]
fn probe_samples_become_ivf_unit_costs_in_access_stats() {
    let fixture = Fixture::new();
    let keys = Keys::default();
    let plan = fixture.plan();
    let pointer = plan.chunk_reads()[0].pointer();
    let entry = entry(&fixture.view, pointer);
    let ChunkOpen::Codes(chunk) =
        open_chunk(&keys, pointer, entry, &fixture.frames[&pointer]).unwrap()
    else {
        panic!("live chunk should open");
    };
    fixture.budget.insert_chunk(
        ChunkKey::new(pointer, entry.domain()),
        chunk,
        Duration::ZERO,
    );
    let lists = fixture.lists(fixture.plan(), &keys);
    let admitted = lists.record_keys();
    let (_, outcome) = rescore(lists, &admitted, &fixture.rows);
    let samples = outcome.samples();

    assert_eq!(outcome.io_wait(), timing().io_wait * 2);
    assert_eq!(outcome.hop(), timing().hop.unwrap() * 2);
    assert_eq!(samples.io_round(), [timing().hop; 2]);
    assert_eq!(
        samples.chunk_byte_cold(),
        picoseconds_per_byte(timing().io_wait, outcome.chunk_bytes_read())
    );
    assert_eq!(
        samples.record_row(),
        time_per_unit(Duration::from_micros(60), admitted.len())
    );
    assert!(samples.chunk_byte_cached().is_some());
    assert!(samples.seal_open().is_some());
    assert!(samples.code_score().is_some());
    assert!(samples.row_random().is_some());

    let costs = VectorAccessCosts::default();
    costs.record_ivf(samples);
    let vectors = ResidentSpaceVectors::new(fixture.identity, Default::default());
    assert_eq!(
        costs
            .access_stats(&vectors, AnnState::Absent, Duration::from_secs(1))
            .costs()
            .ivf(),
        IvfCosts::new(
            timing().hop,
            samples.chunk_byte_cached().map(ByteCost::new),
            samples.chunk_byte_cold().map(ByteCost::new),
            samples.seal_open(),
            samples.code_score(),
            samples.row_random(),
            samples.record_row(),
        ),
    );
}
