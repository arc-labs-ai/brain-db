use std::time::Duration;

use brain_core::{MemoryId, SpaceId, VECTOR_DIM};
use brain_index::ivf::chunk::{self, ChunkRow, DecodedChunk};
use brain_index::rabitq::{CodeBits, RabitqEncoder, RotatedCentroid, Rotation};
use brain_storage::frames::FRAME_NONCE_BYTES;
use brain_storage::layout::SpacePaths;
use brain_storage::namespace_catalog::NamespaceUuid;
use brain_storage::vector_index::{ChunkSegmentWriter, IndexBinding, Manifest, ManifestDraft};
use brain_storage::{GenerationFileIdentity, SpaceIdentity};

use super::disk_ivf::{
    Calibration, ChunkEntry, ChunkLevel, DiskIvfView, KeyDomain, ListRow, ManifestOpenRefused,
    ManifestOpener, ManifestPayload,
};
use super::disk_ivf_tail::BacklogBound;

pub struct Plaintext;

impl ManifestOpener for Plaintext {
    fn open(&self, manifest: &Manifest) -> Result<Vec<u8>, ManifestOpenRefused> {
        Ok(manifest.sealed_payload().to_vec())
    }
}

pub fn fixture_view(sequence: u64, placed: &[MemoryId]) -> (DiskIvfView, Option<DecodedChunk>) {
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

pub fn bits() -> CodeBits {
    CodeBits::new(1).unwrap()
}

pub fn bound(rows: u64) -> Option<BacklogBound> {
    let exact_row = Duration::from_nanos(1);
    BacklogBound::from_costs(
        Duration::from_nanos(rows) + exact_row,
        Some(exact_row),
        Some(exact_row),
    )
}
