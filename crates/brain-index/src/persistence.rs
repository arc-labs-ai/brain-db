//! Snapshot persistence for `HnswIndex`.
//!
//! ## File layout
//!
//! A snapshot is a **directory** containing three files at the same
//! `basename` (hnsw_rs's `Hnsw::file_dump` writes two; the wrapper is
//! the third):
//!
//! - `<basename>.hnsw.graph` — hnsw_rs's graph dump.
//! - `<basename>.hnsw.data`  — hnsw_rs's data dump.
//! - `<basename>.brain`      — our wrapper (this module). Written
//!   **last** so its presence is the marker for "snapshot complete".
//!   The wrapper body carries BLAKE3 hashes of each sibling so cross-
//!   file integrity is verifiable from the wrapper alone.
//!
//! ### `.brain` layout
//!
//! ```text
//! offset  size  field
//! ------  ----  -----
//!    0    4     magic = b"BHNS"
//!    4    16    shard_uuid: [u8; 16]
//!   20    8     taken_at_lsn: u64 LE
//!   28    8     graph_node_count: u64 LE  (= IdMap.len at save time)
//!   36    4     m: u32 LE
//!   40    4     ef_construction: u32 LE
//!   44    4     ef_search: u32 LE
//!   48    4     ef_search_max: u32 LE
//!   52    4     vector_dim: u32 LE  (= D)
//!   56    4     ef_factor: u32 LE
//!   60    4     header_crc32c: u32 LE  (CRC32C over bytes [0..60])
//!   ─────────────  64-byte header ends ──────────────
//!   64    4     id_map_count: u32 LE
//!   68   N×20   id_map entries: [u8; 16] memory_id + u32 LE internal_id
//!    .    4     next_internal_id: u32 LE
//!    .    8     tombstone_word_count: u64 LE
//!    .   M×8   tombstone bitmap: u64 LE words
//!    .    4     tombstone_set_count: u32 LE (TombstoneBitmap.count)
//!    .   32    graph_hash: BLAKE3 of <basename>.hnsw.graph
//!    .   32    data_hash:  BLAKE3 of <basename>.hnsw.data
//!    .    8     footer: BLAKE3(file[..footer]) truncated to u64 LE
//! ```

//! ### Derived-index body layout
//!
//! ```text
//! offset  size  field
//! ------  ----  -----
//!    0    32    source_digest: BLAKE3 digest of authoritative rows
//!   32     4    forward_key_count: u32 LE
//!   36   N×K    forward keys, each K bytes
//!    .     8    tombstone_word_count: u64 LE
//!    .   M×8    tombstone bitmap words: u64 LE
//!    .     4    tombstone_set_count: u32 LE
//!    .    32    graph_hash: BLAKE3 of <basename>.hnsw.graph
//!    .    32    data_hash: BLAKE3 of <basename>.hnsw.data
//! ```

use std::io::Read;

use crate::idmap::IdMap;
use crate::params::{IndexParams, IndexParamsError};
use crate::tombstones::TombstoneBitmap;

/// Magic bytes at the start of every `.brain` file.
pub const BRAIN_MAGIC: [u8; 4] = *b"BHNS";

/// Size of the fixed-width header (bytes 0..=63).
pub const HEADER_LEN: usize = 64;

/// Size of the BLAKE3-truncated footer.
pub const FOOTER_LEN: usize = 8;

/// Incrementally computes the identity of authoritative rows for a derived index.
///
/// Fields are length-delimited and the completed row count is absorbed into the
/// digest, so ordering, content, field boundaries, and row cardinality all affect
/// the result.
pub struct SourceDigest {
    hasher: blake3::Hasher,
    row_count: u64,
}

impl SourceDigest {
    /// Starts a digest in a domain namespace such as `"entity"` or `"statement"`.
    pub fn new(domain: &str) -> Self {
        let mut digest = Self {
            hasher: blake3::Hasher::new(),
            row_count: 0,
        };
        digest.absorb_field(domain.as_bytes());
        digest
    }

    /// Adds one length-delimited field to the digest.
    pub fn absorb_field(&mut self, field: &[u8]) {
        let len = u64::try_from(field.len()).expect("invariant: field length fits in u64");
        self.hasher.update(&len.to_le_bytes());
        self.hasher.update(field);
    }

    /// Adds one authoritative row, preserving its key/payload boundary and count.
    pub fn absorb_row(&mut self, key: &[u8], payload: &[u8]) {
        self.absorb_field(key);
        self.absorb_field(payload);
        self.row_count = self
            .row_count
            .checked_add(1)
            .expect("invariant: row count fits in u64");
    }

    /// Finalizes the digest after absorbing all authoritative rows.
    #[must_use]
    pub fn finish(mut self) -> [u8; 32] {
        self.hasher.update(&self.row_count.to_le_bytes());
        *self.hasher.finalize().as_bytes()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SnapshotError {
    /// The snapshot or one of its sibling files could not be read.
    #[error("snapshot I/O: {0}")]
    Io(#[from] std::io::Error),
    /// The snapshot bytes, identity, or sibling files are invalid.
    #[error("snapshot invalid: {0}")]
    Corrupt(String),
    /// The snapshot graph was built with different construction parameters or dimension.
    #[error("snapshot graph parameters differ: M {snapshot_m} vs {configured_m}, ef_construction {snapshot_ef_construction} vs {configured_ef_construction}, dimension {snapshot_dim} vs {configured_dim}")]
    ParamsMismatch {
        snapshot_m: u32,
        configured_m: u32,
        snapshot_ef_construction: u32,
        configured_ef_construction: u32,
        snapshot_dim: u32,
        configured_dim: u32,
    },
    /// The snapshot cache does not describe the current authoritative rows.
    #[error("snapshot is stale: authoritative rows no longer digest to the recorded value")]
    Stale,
}

/// Serialized metadata for a derived HNSW snapshot, excluding its fixed header and footer.
pub struct DerivedBody {
    /// The encoded body bytes in the layout documented in the module header.
    pub bytes: Vec<u8>,
}

impl DerivedBody {
    /// Encodes source identity, forward keys, tombstones, and sibling-file hashes.
    ///
    /// The byte layout is: `source_digest[32]`, `forward_key_count u32 LE`,
    /// `forward_keys`, `tombstone_word_count u64 LE`, tombstone words as `u64 LE`,
    /// `tombstone_set_count u32 LE`, `graph_hash[32]`, and `data_hash[32]`.
    #[must_use]
    pub fn encode(
        source_digest: &[u8; 32],
        forward_keys: &[&[u8]],
        tombstones: &TombstoneBitmap,
        graph_hash: [u8; 32],
        data_hash: [u8; 32],
    ) -> Self {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(source_digest);
        bytes.extend_from_slice(
            &u32::try_from(forward_keys.len())
                .expect("invariant: forward count fits in u32")
                .to_le_bytes(),
        );
        for key in forward_keys {
            bytes.extend_from_slice(key);
        }
        let words = tombstones.raw_words();
        bytes.extend_from_slice(
            &u64::try_from(words.len())
                .expect("invariant: word count fits in u64")
                .to_le_bytes(),
        );
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(
            &u32::try_from(tombstones.count())
                .expect("invariant: tombstone count fits in u32")
                .to_le_bytes(),
        );
        bytes.extend_from_slice(&graph_hash);
        bytes.extend_from_slice(&data_hash);
        Self { bytes }
    }
}

/// Validated fields decoded from a derived-index body.
pub struct ParsedDerivedBody {
    /// Digest of the authoritative rows used to build the cache.
    pub source_digest: [u8; 32],
    /// Forward keys in the graph's internal-node order.
    pub forward_keys: Vec<Vec<u8>>,
    /// Raw tombstone bitmap words.
    pub tombstone_words: Vec<u64>,
    /// Number of set bits represented by the bitmap.
    pub tombstone_set_count: u32,
    /// Digest recorded for the sibling graph file.
    pub graph_hash: [u8; 32],
    /// Digest recorded for the sibling data file.
    pub data_hash: [u8; 32],
}

impl ParsedDerivedBody {
    /// Parses a body with fixed-width forward keys and rejects truncation or trailing bytes.
    pub fn parse(mut bytes: &[u8], key_len: usize) -> Result<Self, BodyError> {
        let source_digest = read_array_32(&mut bytes)?;
        let count = read_u32(&mut bytes)?;
        let keys = take_records(&mut bytes, u64::from(count), key_len)?;
        let word_count = read_u64(&mut bytes)?;
        let words = take_records(&mut bytes, word_count, 8)?;
        let tombstone_set_count = read_u32(&mut bytes)?;
        let graph_hash = read_array_32(&mut bytes)?;
        let data_hash = read_array_32(&mut bytes)?;
        if !bytes.is_empty() {
            return Err(BodyError::TrailingBytes(bytes.len()));
        }
        let forward_keys = keys
            .chunks_exact(key_len.max(1))
            .map(<[u8]>::to_vec)
            .collect();
        let tombstone_words = decode_words(words)?;
        Ok(Self {
            source_digest,
            forward_keys,
            tombstone_words,
            tombstone_set_count,
            graph_hash,
            data_hash,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// HNSW graph parameters and recorded query settings in a derived snapshot.
///
/// `capacity_hint` is intentionally excluded because `hnsw_rs` uses it only to
/// pre-size internal tables; it cannot change the graph a snapshot describes.
pub struct ParamsFingerprint {
    /// HNSW graph connectivity parameter.
    pub m: u32,
    /// Construction-time graph search breadth.
    pub ef_construction: u32,
    /// Recorded query-time graph search breadth.
    pub ef_search: u32,
    /// Recorded maximum query-time search breadth.
    pub ef_search_max: u32,
    /// Embedding dimension represented by the graph.
    pub vector_dim: u32,
}

impl ParamsFingerprint {
    /// Builds the persisted header fields for the graph parameters and query settings.
    /// Derived indexes record the default `ef_factor` in the header and omit it from matching.
    #[must_use]
    pub fn header(&self, shard_uuid: [u8; 16], taken_at_lsn: u64, graph_node_count: u64) -> Header {
        Header {
            shard_uuid,
            taken_at_lsn,
            graph_node_count,
            m: self.m,
            ef_construction: self.ef_construction,
            ef_search: self.ef_search,
            ef_search_max: self.ef_search_max,
            vector_dim: self.vector_dim,
            ef_factor: IndexParams::default().ef_factor as u32,
        }
    }
    /// Reports whether a persisted header describes the same graph parameters.
    #[must_use]
    pub fn matches(&self, header: &Header) -> bool {
        self.m == header.m
            && self.ef_construction == header.ef_construction
            && self.vector_dim == header.vector_dim
    }
}

/// Parsed `.brain` header. Validated by [`Header::parse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub shard_uuid: [u8; 16],
    pub taken_at_lsn: u64,
    pub graph_node_count: u64,
    pub m: u32,
    pub ef_construction: u32,
    pub ef_search: u32,
    pub ef_search_max: u32,
    pub vector_dim: u32,
    ef_factor: u32,
}

impl Header {
    /// Build a header from a live `HnswIndex`'s state.
    #[must_use]
    pub fn new<const D: usize>(
        shard_uuid: [u8; 16],
        taken_at_lsn: u64,
        graph_node_count: u64,
        params: IndexParams,
    ) -> Self {
        Self {
            shard_uuid,
            taken_at_lsn,
            graph_node_count,
            m: u32::try_from(params.m).expect("invariant: HNSW M is small and fits in u32"),
            ef_construction: u32::try_from(params.ef_construction)
                .expect("invariant: ef_construction is small and fits in u32"),
            ef_search: u32::try_from(params.ef_search)
                .expect("invariant: ef_search is small and fits in u32"),
            ef_search_max: u32::try_from(params.ef_search_max)
                .expect("invariant: ef_search_max is small and fits in u32"),
            ef_factor: u32::try_from(params.ef_factor)
                .expect("invariant: ef_factor is small and fits in u32"),
            vector_dim: u32::try_from(D)
                .expect("invariant: embedding dim is small and fits in u32"),
        }
    }

    /// Restore the memory graph's validated HNSW settings.
    pub fn index_params(&self) -> Result<IndexParams, IndexParamsError> {
        let params = IndexParams {
            m: self.m as usize,
            ef_construction: self.ef_construction as usize,
            ef_search: self.ef_search as usize,
            ef_search_max: self.ef_search_max as usize,
            ef_factor: self.ef_factor as usize,
        };
        params.validate()?;
        Ok(params)
    }

    /// Serialize the header into a 64-byte buffer including the CRC.
    #[must_use]
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[0..4].copy_from_slice(&BRAIN_MAGIC);
        out[4..20].copy_from_slice(&self.shard_uuid);
        out[20..28].copy_from_slice(&self.taken_at_lsn.to_le_bytes());
        out[28..36].copy_from_slice(&self.graph_node_count.to_le_bytes());
        out[36..40].copy_from_slice(&self.m.to_le_bytes());
        out[40..44].copy_from_slice(&self.ef_construction.to_le_bytes());
        out[44..48].copy_from_slice(&self.ef_search.to_le_bytes());
        out[48..52].copy_from_slice(&self.ef_search_max.to_le_bytes());
        out[52..56].copy_from_slice(&self.vector_dim.to_le_bytes());
        out[56..60].copy_from_slice(&self.ef_factor.to_le_bytes());
        let crc = crc32c::crc32c(&out[..60]);
        out[60..64].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Parse and validate the header from a 64-byte prefix.
    pub fn parse(bytes: &[u8]) -> Result<Self, HeaderError> {
        if bytes.len() < HEADER_LEN {
            return Err(HeaderError::Truncated {
                expected: HEADER_LEN,
                got: bytes.len(),
            });
        }
        let magic: [u8; 4] = bytes[0..4]
            .try_into()
            .expect("invariant: HEADER_LEN length checked above guarantees 4 magic bytes");
        if magic != BRAIN_MAGIC {
            return Err(HeaderError::BadMagic(magic));
        }
        let stored_crc = u32::from_le_bytes(
            bytes[60..64]
                .try_into()
                .expect("invariant: HEADER_LEN length checked above guarantees these 4 bytes"),
        );
        let computed_crc = crc32c::crc32c(&bytes[..60]);
        if stored_crc != computed_crc {
            return Err(HeaderError::BadCrc {
                expected: computed_crc,
                got: stored_crc,
            });
        }
        Ok(Self {
            shard_uuid: bytes[4..20]
                .try_into()
                .expect("invariant: HEADER_LEN length checked above guarantees these 16 bytes"),
            taken_at_lsn: u64::from_le_bytes(
                bytes[20..28]
                    .try_into()
                    .expect("invariant: HEADER_LEN length checked above guarantees these 8 bytes"),
            ),
            graph_node_count: u64::from_le_bytes(
                bytes[28..36]
                    .try_into()
                    .expect("invariant: HEADER_LEN length checked above guarantees these 8 bytes"),
            ),
            m: u32::from_le_bytes(
                bytes[36..40]
                    .try_into()
                    .expect("invariant: HEADER_LEN length checked above guarantees these 4 bytes"),
            ),
            ef_construction: u32::from_le_bytes(
                bytes[40..44]
                    .try_into()
                    .expect("invariant: HEADER_LEN length checked above guarantees these 4 bytes"),
            ),
            ef_search: u32::from_le_bytes(
                bytes[44..48]
                    .try_into()
                    .expect("invariant: HEADER_LEN length checked above guarantees these 4 bytes"),
            ),
            ef_search_max: u32::from_le_bytes(
                bytes[48..52]
                    .try_into()
                    .expect("invariant: HEADER_LEN length checked above guarantees these 4 bytes"),
            ),
            ef_factor: u32::from_le_bytes(
                bytes[56..60]
                    .try_into()
                    .expect("invariant: HEADER_LEN length checked above guarantees these 4 bytes"),
            ),
            vector_dim: u32::from_le_bytes(
                bytes[52..56]
                    .try_into()
                    .expect("invariant: HEADER_LEN length checked above guarantees these 4 bytes"),
            ),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderError {
    Truncated { expected: usize, got: usize },
    BadMagic([u8; 4]),
    BadCrc { expected: u32, got: u32 },
}

/// Encoded payload to write into the `.brain` file body (everything
/// between the 64-byte header and the 8-byte footer).
pub struct Body {
    pub bytes: Vec<u8>,
}

impl Body {
    /// Encode the id_map + tombstone bitmap state + sibling-file hashes.
    /// The two hashes bind the wrapper to its `.hnsw.graph` and
    /// `.hnsw.data` siblings — load-time verification hashes each
    /// sibling and matches against these fields.
    #[must_use]
    pub fn encode(
        id_map: &IdMap,
        next_internal_id: u32,
        tombstones: &TombstoneBitmap,
        graph_hash: [u8; 32],
        data_hash: [u8; 32],
    ) -> Self {
        let mut bytes = Vec::new();

        // id_map entries.
        let count = u32::try_from(id_map.len())
            .expect("invariant: id_map len bounded by u32 internal-id space");
        bytes.extend_from_slice(&count.to_le_bytes());
        for entry in id_map.iter_forward() {
            bytes.extend_from_slice(&entry.0);
            bytes.extend_from_slice(&entry.1.to_le_bytes());
        }

        // next_internal_id.
        bytes.extend_from_slice(&next_internal_id.to_le_bytes());

        // Tombstone bitmap.
        let words = tombstones.raw_words();
        let word_count = u64::try_from(words.len())
            .expect("invariant: bitmap word count is a usize and fits in u64");
        bytes.extend_from_slice(&word_count.to_le_bytes());
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let set_count = u32::try_from(tombstones.count())
            .expect("invariant: tombstone count bounded by u32 internal-id space");
        bytes.extend_from_slice(&set_count.to_le_bytes());

        // Sibling hashes are stored in graph, data order.
        bytes.extend_from_slice(&graph_hash);
        bytes.extend_from_slice(&data_hash);

        Self { bytes }
    }
}

/// Parsed body state, ready to be installed into a fresh `HnswIndex`.
pub struct ParsedBody {
    pub id_map_entries: Vec<([u8; 16], u32)>,
    pub next_internal_id: u32,
    pub tombstone_words: Vec<u64>,
    pub tombstone_set_count: u32,
    pub graph_hash: [u8; 32],
    pub data_hash: [u8; 32],
}

impl ParsedBody {
    /// Decode the body bytes. Caller has already validated the header
    /// and the BLAKE3 footer.
    pub fn parse(mut bytes: &[u8]) -> Result<Self, BodyError> {
        let id_map_count = read_u32(&mut bytes)?;
        let mut entries = take_records(&mut bytes, u64::from(id_map_count), 20)?;
        let next_internal_id = read_u32(&mut bytes)?;
        let word_count = read_u64(&mut bytes)?;
        let words = take_records(&mut bytes, word_count, 8)?;
        let tombstone_set_count = read_u32(&mut bytes)?;
        let graph_hash = read_array_32(&mut bytes)?;
        let data_hash = read_array_32(&mut bytes)?;
        if !bytes.is_empty() {
            return Err(BodyError::TrailingBytes(bytes.len()));
        }
        let mut id_map_entries = Vec::with_capacity(entries.len() / 20);
        while !entries.is_empty() {
            let key = read_array_16(&mut entries)?;
            let value = read_u32(&mut entries)?;
            id_map_entries.push((key, value));
        }
        let tombstone_words = decode_words(words)?;
        Ok(Self {
            id_map_entries,
            next_internal_id,
            tombstone_words,
            tombstone_set_count,
            graph_hash,
            data_hash,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyError {
    Truncated,
    TrailingBytes(usize),
}

fn take_records<'a>(bytes: &mut &'a [u8], count: u64, width: usize) -> Result<&'a [u8], BodyError> {
    if width == 0 && count != 0 {
        return Err(BodyError::Truncated);
    }
    let count = usize::try_from(count).map_err(|_| BodyError::Truncated)?;
    let len = count.checked_mul(width).ok_or(BodyError::Truncated)?;
    let (records, rest) = bytes.split_at_checked(len).ok_or(BodyError::Truncated)?;
    *bytes = rest;
    Ok(records)
}

fn decode_words(mut bytes: &[u8]) -> Result<Vec<u64>, BodyError> {
    let mut words = Vec::with_capacity(bytes.len() / 8);
    while !bytes.is_empty() {
        words.push(read_u64(&mut bytes)?);
    }
    Ok(words)
}

fn read_u32(bytes: &mut &[u8]) -> Result<u32, BodyError> {
    if bytes.len() < 4 {
        return Err(BodyError::Truncated);
    }
    let v = u32::from_le_bytes(
        bytes[..4]
            .try_into()
            .expect("invariant: length checked above guarantees 4 bytes"),
    );
    *bytes = &bytes[4..];
    Ok(v)
}

fn read_u64(bytes: &mut &[u8]) -> Result<u64, BodyError> {
    if bytes.len() < 8 {
        return Err(BodyError::Truncated);
    }
    let v = u64::from_le_bytes(
        bytes[..8]
            .try_into()
            .expect("invariant: length checked above guarantees 8 bytes"),
    );
    *bytes = &bytes[8..];
    Ok(v)
}

fn read_array_16(bytes: &mut &[u8]) -> Result<[u8; 16], BodyError> {
    if bytes.len() < 16 {
        return Err(BodyError::Truncated);
    }
    let v: [u8; 16] = bytes[..16]
        .try_into()
        .expect("invariant: length checked above guarantees 16 bytes");
    *bytes = &bytes[16..];
    Ok(v)
}

fn read_array_32(bytes: &mut &[u8]) -> Result<[u8; 32], BodyError> {
    if bytes.len() < 32 {
        return Err(BodyError::Truncated);
    }
    let v: [u8; 32] = bytes[..32]
        .try_into()
        .expect("invariant: length checked above guarantees 32 bytes");
    *bytes = &bytes[32..];
    Ok(v)
}

/// Compute the BLAKE3-truncated-to-u64 footer for the file's
/// pre-footer bytes.
#[must_use]
pub fn compute_footer(pre_footer: &[u8]) -> [u8; FOOTER_LEN] {
    let h = blake3::hash(pre_footer);
    let mut footer = [0u8; FOOTER_LEN];
    footer.copy_from_slice(&h.as_bytes()[..FOOTER_LEN]);
    footer
}

/// Verify the footer matches BLAKE3 of `file_bytes[..file_bytes.len() - FOOTER_LEN]`.
#[must_use]
pub fn verify_footer(file_bytes: &[u8]) -> bool {
    if file_bytes.len() < FOOTER_LEN {
        return false;
    }
    let split = file_bytes.len() - FOOTER_LEN;
    let expected = compute_footer(&file_bytes[..split]);
    expected == file_bytes[split..]
}

/// Read the full `.brain` file into memory.
pub fn read_brain_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Computes the BLAKE3 digest of a snapshot sibling file.
fn blake3_file(path: &std::path::Path) -> Result<[u8; 32], SnapshotError> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Saves a derived index and writes its wrapper last as the completion marker.
///
/// The snapshot is a cache over authoritative redb rows. Callers must retain the
/// source digest for those rows. The function writes no wrapper for an empty
/// index; for a non-empty index, `<basename>.brain` is written last so a crash
/// during the save leaves a snapshot that cannot load.
pub fn save_derived_snapshot(
    inner: &hnsw_rs::prelude::Hnsw<'static, f32, hnsw_rs::prelude::DistCosine>,
    dir: &std::path::Path,
    basename: &str,
    header: Header,
    forward_keys: &[&[u8]],
    tombstones: &TombstoneBitmap,
    source_digest: &[u8; 32],
) -> Result<(), SnapshotError> {
    use hnsw_rs::api::AnnT;
    inner
        .file_dump(dir, basename)
        .map_err(|e| SnapshotError::Corrupt(format!("hnsw_rs dump: {e}")))?;
    let graph_hash = blake3_file(&dir.join(format!("{basename}.hnsw.graph")))?;
    let data_hash = blake3_file(&dir.join(format!("{basename}.hnsw.data")))?;
    let body = DerivedBody::encode(
        source_digest,
        forward_keys,
        tombstones,
        graph_hash,
        data_hash,
    );
    let mut wrapper = Vec::with_capacity(HEADER_LEN + body.bytes.len() + FOOTER_LEN);
    wrapper.extend_from_slice(&header.encode());
    wrapper.extend_from_slice(&body.bytes);
    wrapper.extend_from_slice(&compute_footer(&wrapper));
    std::fs::write(dir.join(format!("{basename}.brain")), wrapper)?;
    Ok(())
}

pub struct LoadedDerived {
    /// The loaded HNSW graph and data.
    pub inner: hnsw_rs::prelude::Hnsw<'static, f32, hnsw_rs::prelude::DistCosine>,
    /// Forward keys in internal-node order.
    pub forward_keys: Vec<Vec<u8>>,
    /// Tombstoned internal-node identifiers.
    pub tombstones: TombstoneBitmap,
    /// Authoritative log sequence number recorded at save time.
    pub taken_at_lsn: u64,
}

/// Requires a valid derived snapshot wrapper, matching shard identity, valid sibling
/// hashes, and header and graph node counts that match the forward-key count.
/// Returns `SnapshotError::ParamsMismatch` when M, construction breadth, or
/// vector dimension differs from the configured graph parameters. Recorded query
/// settings do not affect compatibility.
///
/// A snapshot is a cache over authoritative redb rows. It is served only when
/// the recorded source digest still matches those rows; every other outcome is
/// an error that the caller answers with a rebuild.
pub fn load_derived_snapshot(
    dir: &std::path::Path,
    basename: &str,
    key_len: usize,
    expected_shard_uuid: [u8; 16],
    expected_source_digest: &[u8; 32],
    expected_params: ParamsFingerprint,
) -> Result<LoadedDerived, SnapshotError> {
    let wrapper = read_brain_file(&dir.join(format!("{basename}.brain")))?;
    if !verify_footer(&wrapper) {
        return Err(SnapshotError::Corrupt(
            "wrapper footer BLAKE3 mismatch".into(),
        ));
    }
    if wrapper.len() < HEADER_LEN + FOOTER_LEN {
        return Err(SnapshotError::Corrupt(
            "wrapper smaller than header+footer".into(),
        ));
    }
    let header = Header::parse(&wrapper[..HEADER_LEN])
        .map_err(|e| SnapshotError::Corrupt(format!("wrapper header: {e:?}")))?;
    if header.shard_uuid != expected_shard_uuid {
        return Err(SnapshotError::Corrupt(format!(
            "shard_uuid mismatch: expected {:?}, got {:?}",
            expected_shard_uuid, header.shard_uuid
        )));
    }
    if !expected_params.matches(&header) {
        return Err(SnapshotError::ParamsMismatch {
            snapshot_m: header.m,
            configured_m: expected_params.m,
            snapshot_ef_construction: header.ef_construction,
            configured_ef_construction: expected_params.ef_construction,
            snapshot_dim: header.vector_dim,
            configured_dim: expected_params.vector_dim,
        });
    }
    let body = ParsedDerivedBody::parse(&wrapper[HEADER_LEN..wrapper.len() - FOOTER_LEN], key_len)
        .map_err(|e| SnapshotError::Corrupt(format!("wrapper body: {e:?}")))?;
    if body.source_digest != *expected_source_digest {
        return Err(SnapshotError::Stale);
    }
    let key_count = body.forward_keys.len();
    if header.graph_node_count != key_count as u64 {
        return Err(SnapshotError::Corrupt(format!(
            "node count mismatch: header has {}, forward keys have {key_count}",
            header.graph_node_count
        )));
    }
    let graph_path = dir.join(format!("{basename}.hnsw.graph"));
    if blake3_file(&graph_path)? != body.graph_hash {
        return Err(SnapshotError::Corrupt("graph BLAKE3 mismatch".into()));
    }
    if blake3_file(&dir.join(format!("{basename}.hnsw.data")))? != body.data_hash {
        return Err(SnapshotError::Corrupt("data BLAKE3 mismatch".into()));
    }
    let mut graph = std::io::BufReader::new(std::fs::File::open(&graph_path)?);
    let description = hnsw_rs::hnswio::load_description(&mut graph)
        .map_err(|e| SnapshotError::Corrupt(format!("graph description: {e}")))?;
    if description.nb_point != key_count {
        return Err(SnapshotError::Corrupt(format!(
            "node count mismatch: graph has {}, forward keys have {key_count}",
            description.nb_point
        )));
    }
    let next_id = u32::try_from(key_count)
        .map_err(|e| SnapshotError::Corrupt(format!("wrapper key count: {e}")))?;
    let tombstones =
        TombstoneBitmap::from_snapshot(body.tombstone_words, body.tombstone_set_count, next_id)
            .map_err(|e| SnapshotError::Corrupt(format!("wrapper tombstones: {e}")))?;
    let io_ref: &'static mut hnsw_rs::hnswio::HnswIo =
        Box::leak(Box::new(hnsw_rs::hnswio::HnswIo::new(dir, basename)));
    let inner = io_ref
        .load_hnsw::<f32, hnsw_rs::prelude::DistCosine>()
        .map_err(|e| SnapshotError::Corrupt(format!("hnsw_rs load: {e}")))?;
    Ok(LoadedDerived {
        inner,
        forward_keys: body.forward_keys,
        tombstones,
        taken_at_lsn: header.taken_at_lsn,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::IndexParams;

    fn sample_header() -> Header {
        Header::new::<{ crate::params::VECTOR_DIM }>([0xAB; 16], 12345, 100, IndexParams::default())
    }

    #[test]
    fn header_round_trip() {
        let h = sample_header();
        let bytes = h.encode();
        let parsed = Header::parse(&bytes).unwrap();
        assert_eq!(parsed, h);
        assert_eq!(parsed.shard_uuid, [0xAB; 16]);
        assert_eq!(parsed.taken_at_lsn, 12345);
        assert_eq!(parsed.graph_node_count, 100);
        assert_eq!(parsed.m, 16);
        assert_eq!(parsed.vector_dim, brain_core::VECTOR_DIM as u32);
    }

    #[test]
    fn header_rejects_60_byte_layout() {
        let mut bytes = sample_header().encode();
        bytes[..4].copy_from_slice(b"BHNS");
        let old_crc = crc32c::crc32c(&bytes[..56]);
        bytes[56..60].copy_from_slice(&old_crc.to_le_bytes());
        bytes[60..64].fill(0);

        assert!(matches!(
            Header::parse(&bytes),
            Err(HeaderError::BadCrc { .. })
        ));
    }

    #[test]
    fn header_index_params_reject_zero_ef_factor() {
        let mut header = sample_header();
        header.ef_factor = 0;

        assert!(matches!(
            header.index_params(),
            Err(IndexParamsError::EfFactorOutOfRange(0))
        ));
    }

    #[test]
    fn header_round_trip_preserves_ef_factor() {
        let params = IndexParams {
            ef_factor: 4,
            ..IndexParams::default()
        };
        let header = Header::new::<{ crate::params::VECTOR_DIM }>([0xAB; 16], 12345, 100, params);
        let parsed = Header::parse(&header.encode()).unwrap();

        assert_eq!(parsed.index_params().unwrap().ef_factor, 4);
    }

    #[test]
    fn header_rejects_bad_magic() {
        let mut bytes = sample_header().encode();
        bytes[0] = b'X';
        match Header::parse(&bytes) {
            Err(HeaderError::BadMagic(m)) => assert_eq!(m, [b'X', b'H', b'N', b'S']),
            other => panic!("expected BadMagic, got {other:?}"),
        }
    }

    #[test]
    fn header_rejects_bad_crc() {
        let mut bytes = sample_header().encode();
        // Flip a byte inside the header body (the taken_at_lsn field).
        bytes[20] ^= 0xFF;
        match Header::parse(&bytes) {
            Err(HeaderError::BadCrc { .. }) => {}
            other => panic!("expected BadCrc, got {other:?}"),
        }
    }

    #[test]
    fn header_rejects_truncation() {
        let bytes = sample_header().encode();
        assert_eq!(
            Header::parse(&bytes[..HEADER_LEN - 1]),
            Err(HeaderError::Truncated {
                expected: HEADER_LEN,
                got: HEADER_LEN - 1,
            }),
        );
    }

    #[test]
    fn footer_round_trip() {
        let body = b"some body bytes";
        let mut file = Vec::new();
        file.extend_from_slice(body);
        let footer = compute_footer(&file);
        file.extend_from_slice(&footer);
        assert!(verify_footer(&file));
    }

    #[test]
    fn footer_rejects_corrupted_body() {
        let body = b"some body bytes";
        let mut file = Vec::new();
        file.extend_from_slice(body);
        let footer = compute_footer(&file);
        file.extend_from_slice(&footer);
        // Flip a byte in the body — footer no longer matches.
        file[3] ^= 0xFF;
        assert!(!verify_footer(&file));
    }

    #[test]
    fn source_digest_is_order_and_content_sensitive() {
        let make = |rows: &[(&[u8], &[u8])], domain: &str| {
            let mut d = SourceDigest::new(domain);
            for (k, p) in rows {
                d.absorb_row(k, p);
            }
            d.finish()
        };
        let a = make(&[(b"a", b"1"), (b"b", b"2")], "entity");
        assert_ne!(a, make(&[(b"b", b"2"), (b"a", b"1")], "entity"));
        assert_ne!(a, make(&[(b"a", b"1"), (b"b", b"3")], "entity"));
        assert_ne!(a, make(&[(b"a", b"1")], "entity"));
        assert_ne!(a, make(&[(b"a", b"1"), (b"b", b"2")], "statement"));

        let mut row_digest = SourceDigest::new("entity");
        row_digest.absorb_row(b"a", b"1");
        let mut field_digest = SourceDigest::new("entity");
        field_digest.absorb_field(b"a");
        field_digest.absorb_field(b"1");
        assert_ne!(row_digest.finish(), field_digest.finish());

        let mut whole = SourceDigest::new("entity");
        whole.absorb_field(b"ab");
        let mut split = SourceDigest::new("entity");
        split.absorb_field(b"a");
        split.absorb_field(b"b");
        assert_ne!(whole.finish(), split.finish());
    }

    const DERIVED_PARAMS: ParamsFingerprint = ParamsFingerprint {
        m: 4,
        ef_construction: 16,
        ef_search: 8,
        ef_search_max: 32,
        vector_dim: 2,
    };
    const DERIVED_SHARD: [u8; 16] = [0xab; 16];
    const DERIVED_DIGEST: [u8; 32] = [1; 32];

    fn write_derived_fixture(
        dir: &std::path::Path,
        header_count: u64,
        keys: &[&[u8]],
        tombstones: &TombstoneBitmap,
    ) {
        use hnsw_rs::prelude::{DistCosine, Hnsw};

        let graph = Hnsw::new(4, 3, 16, 16, DistCosine);
        graph.insert((&[1.0_f32, 0.0], 0));
        graph.insert((&[0.0, 1.0], 1));
        graph.insert((&[-1.0, 0.0], 2));
        save_derived_snapshot(
            &graph,
            dir,
            "derived",
            DERIVED_PARAMS.header(DERIVED_SHARD, 7, header_count),
            keys,
            tombstones,
            &DERIVED_DIGEST,
        )
        .unwrap();
    }

    fn load_derived_fixture(dir: &std::path::Path) -> Result<LoadedDerived, SnapshotError> {
        load_derived_snapshot(
            dir,
            "derived",
            4,
            DERIVED_SHARD,
            &DERIVED_DIGEST,
            DERIVED_PARAMS,
        )
    }

    #[test]
    fn derived_snapshot_refuses_off_by_one_header() {
        let dir = tempfile::tempdir().unwrap();
        write_derived_fixture(
            dir.path(),
            4,
            &[b"abcd", b"efgh", b"ijkl"],
            &TombstoneBitmap::new(),
        );
        let result = load_derived_fixture(dir.path());
        assert!(matches!(result, Err(SnapshotError::Corrupt(ref message))
            if message == "node count mismatch: header has 4, forward keys have 3"));
    }

    #[test]
    fn derived_snapshot_refuses_graph_count_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        write_derived_fixture(dir.path(), 2, &[b"abcd", b"efgh"], &TombstoneBitmap::new());
        let result = load_derived_fixture(dir.path());
        assert!(matches!(result, Err(SnapshotError::Corrupt(ref message))
            if message == "node count mismatch: graph has 3, forward keys have 2"));
    }

    #[test]
    fn derived_snapshot_restores_hidden_ids() {
        let dir = tempfile::tempdir().unwrap();
        let mut tombstones = TombstoneBitmap::new();
        tombstones.set(0);
        tombstones.set(2);
        write_derived_fixture(dir.path(), 3, &[b"abcd", b"efgh", b"ijkl"], &tombstones);
        let loaded = load_derived_fixture(dir.path()).unwrap();
        let hidden_keys: Vec<_> = (0_u32..3)
            .filter(|&id| loaded.tombstones.is_set(id))
            .map(|id| loaded.forward_keys[id as usize].as_slice())
            .collect();
        assert_eq!(hidden_keys, vec![b"abcd".as_slice(), b"ijkl".as_slice()]);
    }

    #[test]
    fn derived_body_rejects_overrunning_forward_key_count() {
        let mut bytes = vec![0; 32];
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            ParsedDerivedBody::parse(&bytes, 4),
            Err(BodyError::Truncated)
        ));
    }

    #[test]
    fn derived_body_rejects_overflowing_tombstone_word_count() {
        let mut bytes = vec![0; 32];
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            ParsedDerivedBody::parse(&bytes, 4),
            Err(BodyError::Truncated)
        ));
    }

    #[test]
    fn body_rejects_truncated_allocator_cursor() {
        let mut bytes = 1_u32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&[0; 20]);
        bytes.extend_from_slice(&[1, 0, 0]);
        assert!(matches!(
            ParsedBody::parse(&bytes),
            Err(BodyError::Truncated)
        ));
    }

    #[test]
    fn derived_body_round_trips() {
        let mut tombstones = TombstoneBitmap::new();
        tombstones.set(3);
        let digest = [1; 32];
        let graph = [2; 32];
        let data = [3; 32];
        let body = DerivedBody::encode(&digest, &[b"abcd", b"efgh"], &tombstones, graph, data);
        let parsed = ParsedDerivedBody::parse(&body.bytes, 4).unwrap();
        assert_eq!(parsed.source_digest, digest);
        assert_eq!(
            parsed.forward_keys,
            vec![b"abcd".to_vec(), b"efgh".to_vec()]
        );
        assert_eq!(parsed.tombstone_words, tombstones.raw_words());
        assert_eq!(parsed.tombstone_set_count, 1);
        assert_eq!(parsed.graph_hash, graph);
        assert_eq!(parsed.data_hash, data);
    }

    #[test]
    fn derived_body_rejects_truncation_and_trailing_bytes() {
        let body = DerivedBody::encode(
            &[1; 32],
            &[b"abcd"],
            &TombstoneBitmap::new(),
            [2; 32],
            [3; 32],
        );
        assert!(matches!(
            ParsedDerivedBody::parse(&body.bytes[..body.bytes.len() - 1], 4),
            Err(BodyError::Truncated)
        ));
        let mut trailing = body.bytes.clone();
        trailing.push(0);
        assert!(matches!(
            ParsedDerivedBody::parse(&trailing, 4),
            Err(BodyError::TrailingBytes(1))
        ));
    }

    #[test]
    fn params_fingerprint_matches_graph_shape() {
        let fp = ParamsFingerprint {
            m: 1,
            ef_construction: 2,
            ef_search: 3,
            ef_search_max: 4,
            vector_dim: 5,
        };
        let header = fp.header([0; 16], 0, 0);
        assert!(fp.matches(&header));
        for field in 0..6 {
            let mut h = header;
            match field {
                0 => h.m += 1,
                1 => h.ef_construction += 1,
                2 => h.ef_search += 1,
                3 => h.ef_search_max += 1,
                4 => h.vector_dim += 1,
                _ => h.ef_factor += 1,
            };
            assert_eq!(fp.matches(&h), matches!(field, 2 | 3 | 5), "field {field}");
        }
    }
}
