use std::cell::RefCell;
use std::convert::Infallible;
use std::num::NonZeroUsize;

use brain_core::{SpaceId, SubjectId};
use brain_index::ivf::chunk::{self, ChunkRow, DecodedChunk};
use brain_index::rabitq::DistanceBounds;
use brain_metadata::tables::vector_pointer::SealedUnder;
use brain_storage::frames::FRAME_NONCE_BYTES;
use brain_storage::layout::SpacePaths;
use brain_storage::namespace_catalog::NamespaceUuid;
use brain_storage::vector_index::{ChunkSegmentWriter, IndexBinding, Manifest, ManifestDraft};
use brain_storage::{GenerationFileIdentity, SpaceIdentity};
use proptest::prelude::*;

use super::super::disk_ivf::{
    Calibration, ChunkEntry, ChunkLevel, ListRow, ManifestOpenRefused, ManifestOpener,
    ManifestPayload,
};
use super::*;
use crate::executor::VectorBudget;

struct Plaintext;

impl ManifestOpener for Plaintext {
    fn open(&self, manifest: &Manifest) -> Result<Vec<u8>, ManifestOpenRefused> {
        Ok(manifest.sealed_payload().to_vec())
    }
}

fn fixture_view(sequence: u64, placed: &[MemoryId]) -> (DiskIvfView, Option<DecodedChunk>) {
    let identity = SpaceIdentity::new(
        NamespaceUuid::allocate(),
        SpaceId(uuid::Uuid::new_v4()),
        uuid::Uuid::new_v4(),
    )
    .unwrap();
    let binding = IndexBinding::new(identity, GenerationFileIdentity::mint(), [0; 16]);
    let centroids = [[0.0; VECTOR_DIM], [1.0; VECTOR_DIM]];
    let seed = 31;
    let mut pointers = Vec::new();
    let mut chunks = Vec::new();
    let decoded = if placed.is_empty() {
        None
    } else {
        let encoder = RabitqEncoder::new(Rotation::from_seed(seed), bits());
        let center = RotatedCentroid::new(encoder.rotation(), &centroids[0]).unwrap();
        let rows: Vec<_> = placed
            .iter()
            .map(|id| ChunkRow {
                key: id.to_be_bytes(),
                code: encoder.encode(&centroids[0], &center).unwrap(),
            })
            .collect();
        let bytes = chunk::encode(bits(), &rows).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let space = binding.identity().space();
        let paths = SpacePaths::at(dir.path(), space);
        paths.ensure_dirs().unwrap();
        std::fs::create_dir_all(paths.memory_ivf_chunks()).unwrap();
        let mut writer = ChunkSegmentWriter::create(&paths, space, sequence).unwrap();
        let pointer = writer.append(&[0; FRAME_NONCE_BYTES], &bytes).unwrap();
        writer.sync().unwrap();
        pointers.push(pointer);
        chunks.push(
            ChunkEntry::new(
                KeyDomain::Space,
                ChunkLevel::L1 { list: 0 },
                placed.len() as u32,
            )
            .unwrap(),
        );

        let segment = std::fs::read(paths.memory_ivf_chunk_segment(writer.sequence())).unwrap();
        let framed = &segment[pointer.offset() as usize..pointer.end().unwrap() as usize];
        Some(
            DecodedChunk::from_plaintext(pointer.accept(framed).unwrap().sealed().to_vec())
                .unwrap(),
        )
    };
    let payload = ManifestPayload::Base {
        erasure_epoch: 0,
        rotation_seed: seed,
        lists: vec![
            ListRow::new(centroids[0], 0.0, placed.len() as u64, 0).unwrap(),
            ListRow::new(centroids[1], 0.0, 0, 0).unwrap(),
        ],
        calibration: Calibration::default(),
        chunks,
    };
    let manifest = ManifestDraft::base(sequence, binding, pointers)
        .unwrap()
        .finish(&[0; FRAME_NONCE_BYTES], &payload.encode().unwrap())
        .unwrap();
    let view = DiskIvfView::load(
        vec![(sequence, manifest.as_bytes().to_vec())],
        &binding,
        &Plaintext,
    )
    .unwrap();
    (view, decoded)
}

fn bits() -> CodeBits {
    CodeBits::new(1).unwrap()
}

fn row(memory_slot: u64, position: (u64, u64, u16), domain: KeyDomain) -> PendingVectorRow {
    let (segment, offset, index) = position;
    let seal = match domain {
        KeyDomain::Space => SealedUnder::Space,
        KeyDomain::Subject(_) => SealedUnder::Subject,
    };
    PendingVectorRow::new(
        MemoryId::pack(1, memory_slot, 1),
        domain,
        VectorPointer::new(segment, offset, index, seal)
            .unwrap()
            .into(),
    )
}

fn bound(rows: u64) -> Option<BacklogBound> {
    let exact_row = Duration::from_nanos(1);
    BacklogBound::from_costs(
        Duration::from_nanos(rows) + exact_row,
        Some(exact_row),
        Some(exact_row),
    )
}

struct Committed {
    row: PendingVectorRow,
    placed_at: Option<u64>,
    value: f32,
}

impl Committed {
    fn new(row: PendingVectorRow, placed_at: Option<u64>, value: f32) -> Self {
        Self {
            row,
            placed_at,
            value,
        }
    }
}

#[derive(Default)]
struct Snapshot {
    rows: Vec<Committed>,
    pending_calls: RefCell<Vec<(u64, EncodeWatermark, usize)>>,
    vector_calls: RefCell<Vec<Vec<MemoryId>>>,
}

impl PendingRows for Snapshot {
    type Error = Infallible;

    fn pending(
        &self,
        sequence: u64,
        after: EncodeWatermark,
        limit: usize,
    ) -> Result<PendingBatch, Self::Error> {
        self.pending_calls
            .borrow_mut()
            .push((sequence, after, limit));
        let mut pending = self.rows.iter().filter(|record| {
            Some(record.row.position()) > after.position()
                && record.placed_at.is_none_or(|placed| placed > sequence)
        });
        let rows = pending
            .by_ref()
            .take(limit)
            .map(|record| record.row)
            .collect();
        Ok(PendingBatch::new(rows, pending.count() as u64))
    }

    fn read_vectors(
        &self,
        rows: &[PendingVectorRow],
    ) -> Result<Vec<[f32; VECTOR_DIM]>, Self::Error> {
        self.vector_calls
            .borrow_mut()
            .push(rows.iter().map(|row| row.memory()).collect());
        Ok(rows
            .iter()
            .map(|row| {
                let record = self.rows.iter().find(|record| record.row == *row).unwrap();
                [record.value; VECTOR_DIM]
            })
            .collect())
    }
}

#[test]
fn a_row_committed_after_the_last_checkpoint_is_found_by_the_next_recall() {
    let checkpoint = 4;
    let placed = row(9, (1, 0, 0), KeyDomain::Space);
    let in_tail = row(3, (1, 0, 1), KeyDomain::Space);
    let in_backlog = row(2, (1, 16, 0), KeyDomain::Space);
    let (view, chunk) = fixture_view(checkpoint, &[placed.memory()]);
    assert_eq!(view.l1_chunks(0).len(), 1);
    let mut snapshot = Snapshot {
        rows: vec![
            Committed::new(placed, Some(checkpoint), 0.0),
            Committed::new(in_tail, None, 1.0),
        ],
        ..Snapshot::default()
    };
    let budget = VectorBudget::new(TailEntry::bytes(bits()));
    let tails = DiskIvfTails::rebuild(&view, &snapshot, budget.as_ref(), bound(1), bits()).unwrap();
    assert!(!tails.is_empty());
    assert_eq!(
        tails.watermark(),
        EncodeWatermark::After(in_tail.position())
    );

    snapshot.rows.push(Committed::new(in_backlog, None, 2.0));
    let query_vector = [1.0; VECTOR_DIM];
    let rotation = Rotation::from_seed(view.rotation_seed());
    let query = RabitqQuery::new(&query_vector, &rotation).unwrap();
    let mut rerank = RerankSet::new(NonZeroUsize::new(snapshot.rows.len()).unwrap());
    let center = RotatedCentroid::new(&rotation, &view.centroids()[0]).unwrap();
    let list = ListQuery::new(&query, &center).unwrap();
    for (key, code) in chunk.unwrap().codes() {
        rerank.push(list.score(&code), MemoryId::from_be_bytes(*key));
    }
    tails.score(&view, &rotation, &query, &mut rerank).unwrap();
    let (backlog, outcome) = tails
        .scan_backlog(&snapshot, bound(1), &query_vector)
        .unwrap()
        .into_parts();
    assert_eq!(outcome, BacklogOutcome::Complete);
    assert_eq!(backlog.len(), 1);
    assert_eq!(backlog[0].row(), in_backlog);
    assert_eq!(backlog[0].squared_distance(), VECTOR_DIM as f32);
    for candidate in backlog {
        let distance = candidate.squared_distance();
        rerank.push(
            DistanceBounds {
                estimate: distance,
                lower: distance,
                upper: distance,
            },
            candidate.row().memory(),
        );
    }
    let candidates = rerank.finish();
    assert_eq!(candidates[0].0, in_tail.memory());
    assert_eq!(candidates[0].1.estimate, 0.0);
    assert_eq!(candidates.len(), 3);
    assert!(candidates
        .iter()
        .any(|(memory, _)| *memory == placed.memory()));
    assert!(candidates
        .iter()
        .any(|(memory, _)| *memory == in_backlog.memory()));
}

#[test]
fn a_restart_rebuilds_only_the_tail_past_the_watermark() {
    let checkpoint = 4;
    // One row per position in this append segment, with a later segment holding the suffix.
    let placed_rows = 64;
    let mut snapshot = Snapshot::default();
    for frame in 0..placed_rows {
        let row = row(frame + 1, (1, frame, 0), KeyDomain::Space);
        let sequence = checkpoint - frame % 2;
        snapshot.rows.push(Committed::new(row, Some(sequence), 0.0));
    }
    let placed = snapshot
        .rows
        .iter()
        .map(|record| record.row.memory())
        .collect::<Vec<_>>();
    let later = row(200, (2, 0, 0), KeyDomain::Space);
    let unplaced = row(100, (2, 0, 1), KeyDomain::Space);
    snapshot.rows.extend([
        Committed::new(later, Some(checkpoint + 1), 1.0),
        Committed::new(unplaced, None, 1.0),
    ]);
    let (view, _) = fixture_view(checkpoint, &placed);
    let budget = VectorBudget::new(u64::MAX);
    let tails = DiskIvfTails::rebuild(&view, &snapshot, budget.as_ref(), bound(8), bits()).unwrap();

    assert_eq!(tails.len(), 2);
    assert_eq!(
        tails.watermark(),
        EncodeWatermark::After(unplaced.position())
    );
    assert_eq!(unplaced.position().components(), (2, 0, 1));
    assert_eq!(
        *snapshot.pending_calls.borrow(),
        vec![(checkpoint, EncodeWatermark::NothingEncoded, 8)]
    );
    assert_eq!(
        *snapshot.vector_calls.borrow(),
        vec![vec![later.memory(), unplaced.memory()]]
    );
    assert_eq!(budget.pinned(), 2 * TailEntry::bytes(bits()));
}

proptest! {
    #[test]
    fn the_l0_cap_never_costs_more_than_the_probe_estimate(
        estimate in 1..=u64::MAX,
        code_score in 1..=u64::MAX,
    ) {
        let cap = L0Cap::from_costs(
            Some(Duration::from_nanos(estimate)),
            Some(Duration::from_nanos(code_score)),
        ).unwrap();
        let l0_cost = u128::from(cap.codes()) * u128::from(code_score);
        prop_assert!(l0_cost <= u128::from(estimate));
        prop_assert!(l0_cost + u128::from(code_score) > u128::from(estimate));
        prop_assert!(cap.checkpoint_due(cap.codes()));
        prop_assert!(!cap.compaction_due(cap.codes()));
        if let Some(under) = cap.codes().checked_sub(1) {
            prop_assert!(!cap.checkpoint_due(under));
        }
        if let Some(over) = cap.codes().checked_add(1) {
            prop_assert!(cap.compaction_due(over));
        }
    }
}

#[test]
fn unmeasured_or_zero_costs_supply_no_l0_cap() {
    let measured = Some(Duration::from_nanos(1));
    for unavailable in [None, Some(Duration::ZERO)] {
        assert_eq!(L0Cap::from_costs(unavailable, measured), None);
        assert_eq!(L0Cap::from_costs(measured, unavailable), None);
    }
    assert_eq!(
        L0Cap::from_costs(Some(Duration::MAX), measured)
            .unwrap()
            .codes(),
        u64::MAX,
    );
}

#[test]
fn the_backlog_bound_pays_for_exact_rows_with_the_share_left_after_the_probe() {
    let share = Duration::from_nanos(28);
    let exact_row = Some(Duration::from_nanos(5));
    let estimate = |nanos| Some(Duration::from_nanos(nanos));
    assert_eq!(
        BacklogBound::from_costs(share, estimate(6), exact_row)
            .unwrap()
            .rows(),
        4
    );
    assert_eq!(
        BacklogBound::from_costs(share, estimate(28), exact_row)
            .unwrap()
            .rows(),
        0
    );
    assert_eq!(
        BacklogBound::from_costs(share, estimate(29), exact_row)
            .unwrap()
            .rows(),
        0
    );
    assert_eq!(BacklogBound::from_costs(share, estimate(6), None), None);
    assert_eq!(
        BacklogBound::from_costs(share, estimate(6), Some(Duration::ZERO)),
        None
    );
    assert_eq!(BacklogBound::from_costs(share, None, exact_row), None);
}

#[test]
fn a_backlog_past_its_bound_reports_partial_with_the_unscanned_suffix() {
    let (view, _) = fixture_view(4, &[]);
    let mut snapshot = Snapshot::default();
    let rows: Vec<_> = (0..5)
        .map(|i| row(9 - i, (1, i, 0), KeyDomain::Space))
        .collect();
    snapshot
        .rows
        .extend(rows.iter().map(|row| Committed::new(*row, None, 1.0)));
    let budget = VectorBudget::new(u64::MAX);
    let tails = DiskIvfTails::rebuild(&view, &snapshot, budget.as_ref(), bound(2), bits()).unwrap();

    let (scanned, outcome) = tails
        .scan_backlog(&snapshot, bound(2), &[0.0; VECTOR_DIM])
        .unwrap()
        .into_parts();
    assert_eq!(tails.len(), 2);
    assert_eq!(
        scanned
            .iter()
            .map(BacklogCandidate::row)
            .collect::<Vec<_>>(),
        rows[2..4]
    );
    let BacklogOutcome::Partial { after, rows_left } = outcome else {
        panic!("the unscanned suffix must be reported");
    };
    assert_eq!(rows_left.get(), 1);
    assert_eq!(
        snapshot
            .pending(view.sequence(), after, rows_left.get() as usize)
            .unwrap()
            .rows,
        rows[4..]
    );
    assert_eq!(
        *snapshot.vector_calls.borrow(),
        vec![
            vec![rows[0].memory(), rows[1].memory()],
            vec![rows[2].memory(), rows[3].memory()],
        ]
    );
}

#[test]
fn an_unmeasured_backlog_reports_partial_without_reading_vectors() {
    let (view, _) = fixture_view(4, &[]);
    let row = row(5, (1, 0, 0), KeyDomain::Space);
    let snapshot = Snapshot {
        rows: vec![Committed::new(row, None, 0.0)],
        ..Snapshot::default()
    };
    let budget = VectorBudget::new(0);
    let tails = DiskIvfTails::rebuild(&view, &snapshot, budget.as_ref(), None, bits()).unwrap();

    assert!(tails.is_empty());
    assert_eq!(tails.watermark(), EncodeWatermark::NothingEncoded);
    let (scanned, outcome) = tails
        .scan_backlog(&snapshot, None, &[0.0; VECTOR_DIM])
        .unwrap()
        .into_parts();
    assert!(scanned.is_empty());
    assert_eq!(
        outcome,
        BacklogOutcome::Partial {
            after: EncodeWatermark::NothingEncoded,
            rows_left: NonZeroU64::MIN,
        }
    );
    assert_eq!(
        *snapshot.pending_calls.borrow(),
        vec![(view.sequence(), EncodeWatermark::NothingEncoded, 0)]
    );
    assert!(snapshot.vector_calls.borrow().is_empty());
}

#[test]
fn a_tail_rebuild_refused_by_the_budget_pins_nothing() {
    let (view, _) = fixture_view(4, &[]);
    let subject = KeyDomain::Subject(SubjectId::from_bytes([1; 16]));
    let snapshot = Snapshot {
        rows: vec![
            Committed::new(row(1, (1, 0, 0), KeyDomain::Space), None, 0.0),
            Committed::new(row(2, (1, 0, 1), subject), None, 1.0),
        ],
        ..Snapshot::default()
    };
    let bytes_per_entry = TailEntry::bytes(bits());
    let budget = VectorBudget::new(bytes_per_entry);
    let rebuilt = DiskIvfTails::rebuild(&view, &snapshot, budget.as_ref(), bound(2), bits());
    assert!(
        matches!(rebuilt, Err(TailError::OverBudget { bytes, .. }) if bytes == bytes_per_entry)
    );
    assert_eq!(budget.pinned(), 0);
    assert_eq!(budget.reserved(), 0);
    assert!(snapshot.vector_calls.borrow().is_empty());
}

#[test]
fn erasing_a_domain_drops_its_tail_codes_and_releases_its_bytes() {
    let (view, _) = fixture_view(4, &[]);
    let subject = KeyDomain::Subject(SubjectId::from_bytes([1; 16]));
    let space_row = row(2, (1, 0, 1), KeyDomain::Space);
    let snapshot = Snapshot {
        rows: vec![
            Committed::new(row(1, (1, 0, 0), subject), None, 0.0),
            Committed::new(space_row, None, 0.0),
            Committed::new(row(3, (1, 0, 2), subject), None, 1.0),
        ],
        ..Snapshot::default()
    };
    let bytes = TailEntry::bytes(bits());
    let budget = VectorBudget::new(3 * bytes);
    let mut tails =
        DiskIvfTails::rebuild(&view, &snapshot, budget.as_ref(), bound(3), bits()).unwrap();
    let watermark = tails.watermark();
    assert_eq!(budget.pinned(), 3 * bytes);
    assert_eq!(tails.forget_domain(subject), 2);
    assert_eq!(tails.forget_domain(subject), 0);
    assert_eq!(tails.len(), 1);
    assert_eq!(tails.watermark(), watermark);
    assert_eq!(budget.pinned(), bytes);

    let rotation = Rotation::from_seed(view.rotation_seed());
    let query = RabitqQuery::new(&[0.0; VECTOR_DIM], &rotation).unwrap();
    let mut rerank = RerankSet::new(NonZeroUsize::new(snapshot.rows.len()).unwrap());
    tails.score(&view, &rotation, &query, &mut rerank).unwrap();
    assert_eq!(
        rerank
            .finish()
            .iter()
            .map(|(memory, _)| *memory)
            .collect::<Vec<_>>(),
        [space_row.memory()]
    );
    drop(tails);
    assert_eq!(budget.pinned(), 0);
}

#[test]
fn a_tail_entry_costs_the_documented_bytes() {
    // 64-bit ownership holds a 16-byte ID, four 4-byte factors, a
    // 16-byte boxed slice descriptor and a one-byte width padded to 8.
    let entry_bytes = 16 + 4 * 4 + 16 + 8;
    assert_eq!(size_of::<TailEntry>(), entry_bytes);
    for width in [1, CodeBits::MAX] {
        let bits = CodeBits::new(width).unwrap();
        let bytes = entry_bytes + VECTOR_DIM * usize::from(width) / 8;
        assert_eq!(TailEntry::bytes(bits), bytes as u64);
    }
}
