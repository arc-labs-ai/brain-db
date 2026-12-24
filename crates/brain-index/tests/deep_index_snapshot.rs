//! Deep tests for the memory HNSW snapshot (`SharedHnsw::save_snapshot` /
//! `load_snapshot`) and its `.brain` wrapper (`persistence::{Header,
//! ParsedBody, compute_footer}`).
//!
//! The oracle is the loaded index itself: after a save and a load the test
//! reads back params, ids, tombstones and search results and compares them
//! with what was saved. Crafted wrappers carry a valid header CRC and a valid
//! footer, so only the logical checks of the loader stand between them and a
//! running shard. The guarantees proved here:
//!
//! - `round_trip`: a snapshot restores the graph parameters it was built with,
//!   its ids, tombstones and search answers.
//! - `corruption`: a wrapper whose header describes another graph shape or
//!   embedding dimension, whose id map or tombstone bitmap contradicts itself,
//!   or whose counts overrun the body, is refused at load with
//!   `SnapshotCorrupt` (or `BodyError::Truncated` from the parser) instead of
//!   loading, panicking or aborting.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use brain_core::MemoryId;
use brain_index::persistence::{
    compute_footer, read_brain_file, BodyError, Header, ParsedBody, FOOTER_LEN, HEADER_LEN,
};
use brain_index::{HnswError, HnswIndex, IndexParams, SharedHnsw, VECTOR_DIM};

type Vector = [f32; VECTOR_DIM];

const UUID: [u8; 16] = [0x5a; 16];
const BASENAME: &str = "memory";

fn mid(n: u64) -> MemoryId {
    MemoryId::pack(1, n, 1)
}

/// Unit vectors strictly ordered by cosine to `graded(0)`.
fn graded(n: usize) -> Vector {
    let mut v = [0.0; VECTOR_DIM];
    let t = n as f32 / 128.0;
    v[0] = (1.0 - t * t).sqrt();
    v[1 + (n % (VECTOR_DIM - 1))] = t;
    v
}

fn ids(hits: &[(MemoryId, f32)]) -> Vec<MemoryId> {
    hits.iter().map(|(id, _)| *id).collect()
}

/// Save a published graph of `count` graded vectors, `tombstoned` forgotten.
fn save(dir: &Path, params: IndexParams, count: u64, tombstoned: &[u64]) -> HnswIndex {
    let mut idx = HnswIndex::new(params).unwrap();
    for n in 0..count {
        idx.insert(mid(n), &graded(n as usize)).unwrap();
    }
    for &n in tombstoned {
        idx.mark_tombstoned(mid(n)).unwrap();
    }
    let (reader, _writer) = SharedHnsw::from_index(idx);
    assert!(reader.save_snapshot(dir, BASENAME, 42, UUID).unwrap());
    let (loaded, _) = SharedHnsw::load_snapshot(dir, BASENAME, UUID).unwrap();
    loaded
}

fn wrapper_path(dir: &Path) -> std::path::PathBuf {
    dir.join(format!("{BASENAME}.brain"))
}

/// The saved wrapper split into its parsed header and raw body.
fn read_wrapper(dir: &Path) -> (Header, Vec<u8>) {
    let bytes = read_brain_file(&wrapper_path(dir)).unwrap();
    let header = Header::parse(&bytes[..HEADER_LEN]).unwrap();
    let body = bytes[HEADER_LEN..bytes.len() - FOOTER_LEN].to_vec();
    (header, body)
}

/// Write a wrapper with a valid header CRC and a valid footer.
fn write_wrapper(dir: &Path, header: &Header, body: &[u8]) {
    let mut bytes = header.encode().to_vec();
    bytes.extend_from_slice(body);
    let footer = compute_footer(&bytes);
    bytes.extend_from_slice(&footer);
    std::fs::write(wrapper_path(dir), bytes).unwrap();
}

/// Body fields in the layout `persistence` documents.
struct BodyFields {
    id_map: Vec<([u8; 16], u32)>,
    next_internal_id: u32,
    tombstone_words: Vec<u64>,
    tombstone_set_count: u32,
    graph_hash: [u8; 32],
    data_hash: [u8; 32],
}

impl BodyFields {
    fn parse(body: &[u8]) -> Self {
        let parsed = ParsedBody::parse(body).unwrap();
        Self {
            id_map: parsed.id_map_entries,
            next_internal_id: parsed.next_internal_id,
            tombstone_words: parsed.tombstone_words,
            tombstone_set_count: parsed.tombstone_set_count,
            graph_hash: parsed.graph_hash,
            data_hash: parsed.data_hash,
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.id_map.len() as u32).to_le_bytes());
        for (key, internal) in &self.id_map {
            out.extend_from_slice(key);
            out.extend_from_slice(&internal.to_le_bytes());
        }
        out.extend_from_slice(&self.next_internal_id.to_le_bytes());
        out.extend_from_slice(&(self.tombstone_words.len() as u64).to_le_bytes());
        for word in &self.tombstone_words {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(&self.tombstone_set_count.to_le_bytes());
        out.extend_from_slice(&self.graph_hash);
        out.extend_from_slice(&self.data_hash);
        out
    }
}

fn assert_refused(dir: &Path) {
    match SharedHnsw::load_snapshot(dir, BASENAME, UUID) {
        Err(HnswError::SnapshotCorrupt(_)) => {}
        Err(other) => panic!("expected SnapshotCorrupt, got {other:?}"),
        Ok((idx, _)) => panic!(
            "a contradictory wrapper loaded: {} nodes, {} tombstoned",
            idx.len(),
            idx.tombstone_count()
        ),
    }
}

mod round_trip {
    use super::*;

    #[test]
    fn a_reloaded_snapshot_answers_every_query_as_the_saved_graph_did() {
        let dir = tempfile::tempdir().unwrap();
        let mut original = HnswIndex::new(IndexParams::default()).unwrap();
        for n in 0..20 {
            original.insert(mid(n), &graded(n as usize)).unwrap();
        }
        for n in [3, 7, 11] {
            original.mark_tombstoned(mid(n)).unwrap();
        }
        let expected: Vec<_> = (0..20)
            .map(|q| ids(&original.search_all(&graded(q), 5, Some(500))))
            .collect();
        let (reader, _writer) = SharedHnsw::from_index(original);
        assert!(reader.save_snapshot(dir.path(), BASENAME, 9, UUID).unwrap());

        let (loaded, lsn) = SharedHnsw::load_snapshot(dir.path(), BASENAME, UUID).unwrap();
        assert_eq!(lsn, 9);
        assert_eq!(loaded.len(), 20);
        assert_eq!(loaded.tombstone_count(), 3);
        for n in 0..20 {
            assert!(loaded.contains(mid(n)));
            assert_eq!(loaded.is_tombstoned(mid(n)), [3, 7, 11].contains(&n));
        }
        for (q, want) in expected.iter().enumerate() {
            assert_eq!(&ids(&loaded.search_all(&graded(q), 5, Some(500))), want);
        }
    }

    #[test]
    fn an_erased_published_memory_stays_tombstoned_after_a_snapshot_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = HnswIndex::new(IndexParams::default()).unwrap();
        for n in 0..6 {
            idx.insert(mid(n), &graded(n as usize)).unwrap();
        }
        let (reader, mut writer) = SharedHnsw::from_index(idx);
        assert!(writer.erase(mid(4)));
        assert!(reader.save_snapshot(dir.path(), BASENAME, 1, UUID).unwrap());
        let (loaded, _) = SharedHnsw::load_snapshot(dir.path(), BASENAME, UUID).unwrap();
        assert!(loaded.is_tombstoned(mid(4)));
        assert!(!ids(&loaded.search_all(&graded(4), 6, Some(500))).contains(&mid(4)));
    }

    #[test]
    fn a_snapshot_restores_the_params_its_graph_was_built_with() {
        let dir = tempfile::tempdir().unwrap();
        let params = IndexParams {
            m: 32,
            ef_construction: 200,
            ef_search: 128,
            ef_search_max: 400,
            ef_factor: 4,
        };
        let loaded = save(dir.path(), params, 12, &[]);
        assert_eq!(loaded.params(), params);
    }

    /// `resolve_ef` is private, so the configured search ceiling is observed
    /// through its effect: `ef_search_max = 10` caps a k=20 search at 10.
    #[test]
    fn a_reloaded_index_keeps_its_configured_search_ceiling() {
        let dir = tempfile::tempdir().unwrap();
        let params = IndexParams {
            ef_search: 10,
            ef_search_max: 10,
            ..IndexParams::default()
        };
        let loaded = save(dir.path(), params, 25, &[]);
        assert_eq!(loaded.search_all(&graded(0), 20, None).len(), 10);
    }
}

mod corruption {
    use super::*;

    #[test]
    fn a_wrapper_describing_another_graph_shape_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), IndexParams::default(), 8, &[]);
        let (mut header, body) = read_wrapper(dir.path());
        assert_eq!(header.m, 16);
        header.m = 32;
        write_wrapper(dir.path(), &header, &body);
        assert_refused(dir.path());
    }

    #[test]
    fn a_wrapper_describing_another_embedding_dimension_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), IndexParams::default(), 8, &[]);
        let (mut header, body) = read_wrapper(dir.path());
        assert_eq!(header.vector_dim as usize, VECTOR_DIM);
        header.vector_dim = 768;
        write_wrapper(dir.path(), &header, &body);
        assert_refused(dir.path());
    }

    #[test]
    fn an_internal_id_at_or_above_next_internal_id_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), IndexParams::default(), 5, &[]);
        let (header, body) = read_wrapper(dir.path());
        let mut fields = BodyFields::parse(&body);
        assert_eq!(fields.next_internal_id, 5);
        fields.id_map[0].1 = 100;
        write_wrapper(dir.path(), &header, &fields.encode());
        assert_refused(dir.path());
    }

    #[test]
    fn two_memories_sharing_one_internal_id_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), IndexParams::default(), 5, &[]);
        let (header, body) = read_wrapper(dir.path());
        let mut fields = BodyFields::parse(&body);
        let shared = fields.id_map[0].1;
        fields.id_map[1].1 = shared;
        write_wrapper(dir.path(), &header, &fields.encode());
        assert_refused(dir.path());
    }

    #[test]
    fn a_tombstone_count_that_disagrees_with_the_bitmap_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), IndexParams::default(), 5, &[1, 2]);
        let (header, body) = read_wrapper(dir.path());
        let mut fields = BodyFields::parse(&body);
        let popcount: u32 = fields.tombstone_words.iter().map(|w| w.count_ones()).sum();
        assert_eq!((popcount, fields.tombstone_set_count), (2, 2));
        fields.tombstone_set_count = 4;
        write_wrapper(dir.path(), &header, &fields.encode());
        assert_refused(dir.path());
    }

    #[test]
    fn a_wrapper_whose_header_node_count_and_body_agree_still_loads() {
        // Control for the crafted cases: re-encoding an untouched body with
        // the test encoder yields a wrapper the loader accepts.
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), IndexParams::default(), 5, &[1]);
        let (header, body) = read_wrapper(dir.path());
        let fields = BodyFields::parse(&body);
        assert_eq!(fields.encode(), body);
        write_wrapper(dir.path(), &header, &fields.encode());
        let (loaded, _) = SharedHnsw::load_snapshot(dir.path(), BASENAME, UUID).unwrap();
        assert_eq!(loaded.len(), 5);
        assert!(loaded.is_tombstoned(mid(1)));
    }

    /// Valid id map, then `tombstone_word_count = u64::MAX` and nothing else.
    fn body_with_huge_word_count() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&u64::MAX.to_le_bytes());
        out
    }

    #[test]
    fn a_tombstone_word_count_beyond_the_body_is_truncated_not_a_panic() {
        let body = body_with_huge_word_count();
        let parsed = catch_unwind(AssertUnwindSafe(|| ParsedBody::parse(&body).err()));
        assert_eq!(parsed.ok(), Some(Some(BodyError::Truncated)));
    }

    #[test]
    fn a_wrapper_with_an_overrunning_word_count_is_refused_at_load() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), IndexParams::default(), 3, &[]);
        let (header, _) = read_wrapper(dir.path());
        write_wrapper(dir.path(), &header, &body_with_huge_word_count());
        let loaded = catch_unwind(AssertUnwindSafe(|| assert_refused(dir.path())));
        assert!(loaded.is_ok(), "the loader panicked instead of refusing");
    }

    /// Run alone: on a host that refuses the ~86 GB reservation this aborts the
    /// whole test process rather than failing one test.
    #[test]
    fn an_id_map_count_beyond_the_body_is_truncated_not_an_allocation() {
        let mut body = Vec::new();
        body.extend_from_slice(&u32::MAX.to_le_bytes());
        body.extend_from_slice(&[0_u8; 20]);
        let parsed = catch_unwind(AssertUnwindSafe(|| ParsedBody::parse(&body).err()));
        assert_eq!(parsed.ok(), Some(Some(BodyError::Truncated)));
    }
}
