//! A generation's on-disk vector index: sealed code chunks in append-only
//! segments published by a base manifest and its deltas.
//!
//! ## What the store guarantees
//!
//! **A publication is atomic.** A manifest is written to a staging name,
//! synced, linked to its published name (a link never replaces an existing
//! name), and the directory is synced. A crash at any point leaves either the
//! previous view or the new one. A delta's base stays published for as long as
//! any published delta names it. The next open removes staging files.
//!
//! **A chunk is durable before anything names it.** Publishing syncs every
//! segment that holds newly added chunks before the manifest is written.
//!
//! **Only published bytes are read.** Opening validates the current base and
//! its deltas, checks the effective chunk extents against their segments, cuts
//! each segment back to its last live chunk, and removes unnamed segments.
//! Opening reads segment headers and leaves chunk bytes unread. Each chunk
//! read is checked against the CRC32C its pointer carries.
//! Opening is idempotent: a second open finds nothing to repair.
//!
//! **A probe keeps its segments through completion.** Its [`SegmentSet`]
//! holds the descriptors for its view. A retired segment is released on the
//! last pin's drop. The build seat removes it through
//! [`VectorIndexStore::retire_segment`] after the descriptor closes, and the
//! store refuses removal while the published chain still names the segment.
//!
//! **An index answers only for the generation it was built from.** The
//! manifest binds namespace, space, generation, the records file identity and
//! the embedding model fingerprint; opening under any other binding refuses.
//!
//! ## What the store does not do
//!
//! It does not seal or open. Chunks and the manifest payload are sealed by the
//! caller, which authenticates [`ManifestDraft::authenticated_bytes`] with the
//! manifest payload's seal. The caller owns the index directory exclusively
//! while a store is open.

mod chunks;
mod manifest;
mod segment_pins;

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use crate::layout::{memory_ivf_chunk_sequence, memory_ivf_entry, MemoryIvfEntry, SpacePaths};
use crate::page_source::Extent;

pub use chunks::{
    ChunkError, ChunkPointer, ChunkSegmentWriter, SealedChunk, CHUNK_FRAMING_BYTES,
    CHUNK_POINTER_BYTES,
};
pub use manifest::{
    BindingField, IndexBinding, Manifest, ManifestChain, ManifestDraft, ManifestError,
    ManifestKind, MANIFEST_MAGIC,
};
pub use segment_pins::{
    ReleasedSegment, SegmentPinError, SegmentRegistry, SegmentReleaseQueue, SegmentRemoval,
    SegmentSet,
};

/// A refused index operation.
#[derive(Debug, thiserror::Error)]
pub enum VectorIndexError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Chunk(#[from] ChunkError),
    #[error("manifest {sequence}: {source}")]
    Manifest {
        sequence: u64,
        #[source]
        source: ManifestError,
    },
    #[error("{} is not a name the disk vector index writes", path.display())]
    ForeignEntry { path: PathBuf },
    #[error("the published manifest names chunk segment {segment}, which is absent")]
    MissingSegment { segment: u64 },
    #[error("chunk segment {segment} is not named by the published manifest")]
    UnpublishedSegment { segment: u64 },
    #[error("chunk segment {segment} is named by the published manifest")]
    SegmentInUse { segment: u64 },
    #[error("the offered manifest is bound to another generation, records file or model")]
    ForeignManifest,
    #[error("manifest {offered} does not follow the published manifest {published}")]
    StaleSequence { published: u64, offered: u64 },
    #[error("the current view must be rebased before another delta is published")]
    RebaseDue,
    #[error("delta names base {base}, but the published base is {expected:?}")]
    ForeignBase { base: u64, expected: Option<u64> },
    #[error("manifest {sequence} is already published")]
    Conflict { sequence: u64 },
    #[error("chunk segment sequences are exhausted")]
    SequenceExhausted,
}

impl VectorIndexError {
    /// Whether the derived files cannot represent a complete published index.
    pub fn requires_rebuild(&self) -> bool {
        match self {
            Self::Io(error) | Self::Chunk(ChunkError::Io(error)) => {
                matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::UnexpectedEof
                )
            }
            Self::Chunk(_)
            | Self::Manifest { .. }
            | Self::MissingSegment { .. }
            | Self::ForeignEntry { .. } => true,
            _ => false,
        }
    }
}

/// The points of a publication a crash can interrupt, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PublishStep {
    ChunksSynced,
    StagingWritten,
    StagingSynced,
    Linked,
    DirectorySynced,
    Retired,
}

/// One manifest file and its complete read extent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestRead {
    sequence: u64,
    path: PathBuf,
    extent: Extent,
}

impl ManifestRead {
    #[must_use]
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub const fn extent(&self) -> Extent {
        self.extent
    }
}

/// One generation's on-disk vector index, opened and validated.
#[derive(Debug)]
pub struct VectorIndexStore {
    paths: SpacePaths,
    binding: IndexBinding,
    chain: Option<ManifestChain>,
    segments: HashMap<u64, File>,
    next_segment: u64,
}

impl VectorIndexStore {
    /// Open the index under `paths` for `binding`, repairing what a crash left.
    ///
    /// Creates the index directories when absent. Staging manifests, manifests
    /// older than the current base, segments the effective view does not name and
    /// segment bytes past its last chunk are removed, and every change is
    /// synced before success. An index with no manifest opens empty.
    ///
    /// # Errors
    /// A missing base, a damaged or foreign manifest in the chain, an invalid
    /// published extent, a missing or foreign segment, or a name the index
    /// never writes. The caller then discards the index and rebuilds it.
    pub fn open(paths: SpacePaths, binding: IndexBinding) -> Result<Self, VectorIndexError> {
        Self::open_inner(paths, binding, true)
    }

    /// Open while readers can still hold an older publication.
    pub fn open_retaining_history(
        paths: SpacePaths,
        binding: IndexBinding,
    ) -> Result<Self, VectorIndexError> {
        Self::open_inner(paths, binding, false)
    }

    /// Open the published index for retirement, including an index with
    /// no live vector rows from which to resolve its model. The caller
    /// authenticates the selected manifest before using its payload.
    pub fn open_for_erasure(
        paths: SpacePaths,
        identity: crate::SpaceIdentity,
        records: crate::GenerationFileIdentity,
    ) -> Result<Option<Self>, VectorIndexError> {
        let Some(sequence) = newest_manifest(&paths)? else {
            return Ok(None);
        };
        // The clear header is magic, sequence, and five 16-byte binding IDs
        // in order: namespace, space, generation, records and model.
        let mut header = [0; MANIFEST_MAGIC.len() + size_of::<u64>() + 5 * 16];
        let mut file = File::open(paths.memory_ivf_manifest(sequence))?;
        std::io::Read::read_exact(&mut file, &mut header)?;
        let model = *header.last_chunk::<16>().expect("binding model id");
        Self::open_retaining_history(paths, IndexBinding::new(identity, records, model)).map(Some)
    }

    fn open_inner(
        paths: SpacePaths,
        binding: IndexBinding,
        retire: bool,
    ) -> Result<Self, VectorIndexError> {
        create_dir_durable(&paths.memory_ivf_chunks())?;
        let mut manifests = Vec::new();
        for entry in fs::read_dir(paths.memory_ivf())? {
            let entry = entry?;
            match memory_ivf_entry(&entry.file_name()) {
                MemoryIvfEntry::Manifest(sequence) => manifests.push(sequence),
                MemoryIvfEntry::Staging(sequence) => {
                    remove_if_present(&paths.memory_ivf_manifest_staging(sequence))?;
                }
                MemoryIvfEntry::Chunks => {}
                MemoryIvfEntry::Foreign => {
                    return Err(VectorIndexError::ForeignEntry { path: entry.path() });
                }
            }
        }
        manifests.sort_unstable();
        let chain = open_chain(&paths, &binding, &manifests)?;

        let published = chain
            .as_ref()
            .map(|view| by_segment(view.chunks()))
            .unwrap_or_default();
        let space = binding.identity().space();
        let mut segments = HashMap::new();
        let mut next_segment = 0_u64;
        for entry in fs::read_dir(paths.memory_ivf_chunks())? {
            let entry = entry?;
            let Some(sequence) = memory_ivf_chunk_sequence(&entry.file_name()) else {
                return Err(VectorIndexError::ForeignEntry { path: entry.path() });
            };
            next_segment = next_segment.max(
                sequence
                    .checked_add(1)
                    .ok_or(VectorIndexError::SequenceExhausted)?,
            );
            if let Some(pointers) = published.get(&sequence) {
                let file = chunks::open_segment(&paths, space, sequence, true)?;
                let end = chunks::published_end(sequence, pointers, file.metadata()?.len())?;
                if retire {
                    chunks::truncate_to(&file, end)?;
                }
                segments.insert(sequence, file);
            }
        }
        if let Some(segment) = published
            .keys()
            .find(|segment| !segments.contains_key(segment))
        {
            return Err(VectorIndexError::MissingSegment { segment: *segment });
        }
        let mut store = Self {
            paths,
            binding,
            chain,
            segments,
            next_segment,
        };
        if retire {
            store.retire_history()?;
        }
        Ok(store)
    }

    /// Unlink older manifests and unreachable segments after their readers
    /// release them. A retry needs only the current chain.
    pub fn retire_history(&mut self) -> Result<(), VectorIndexError> {
        if let Some(chain) = &self.chain {
            retire_manifests_before(&self.paths, chain.base().sequence())?;
        }
        sync_directory(&self.paths.memory_ivf())?;
        for entry in fs::read_dir(self.paths.memory_ivf_chunks())? {
            let entry = entry?;
            let Some(segment) = memory_ivf_chunk_sequence(&entry.file_name()) else {
                return Err(VectorIndexError::ForeignEntry { path: entry.path() });
            };
            if !self.segments.contains_key(&segment) {
                remove_if_present(&entry.path())?;
            }
        }
        sync_directory(&self.paths.memory_ivf_chunks())?;
        Ok(())
    }

    /// Remove an index whole, so the next open starts empty.
    ///
    /// An absent index is not an error. The parent directory is synced.
    pub fn discard(paths: &SpacePaths) -> io::Result<()> {
        match fs::remove_dir_all(paths.memory_ivf()) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        match sync_directory(&paths.derived()) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            outcome => outcome,
        }
    }

    /// The published view, or `None` for an index never published.
    #[must_use]
    pub const fn chain(&self) -> Option<&ManifestChain> {
        self.chain.as_ref()
    }

    /// The current base and deltas in sequence order, or an empty plan before
    /// the first publication. Recall submits one
    /// [`read_batch`](crate::page_source::PageSource::read_batch) per file in
    /// one I/O round, polling all reads together, and hands the bytes to
    /// [`ManifestChain::decode`] in one blocking step.
    #[must_use]
    pub fn load_plan(&self) -> Vec<ManifestRead> {
        let Some(chain) = &self.chain else {
            return Vec::new();
        };
        chain
            .manifests()
            .map(|manifest| {
                let sequence = manifest.sequence();
                let len =
                    NonZeroUsize::new(manifest.as_bytes().len()).expect("manifest has a header");
                ManifestRead {
                    sequence,
                    path: self.paths.memory_ivf_manifest(sequence),
                    extent: Extent::new(0, len).expect("stored manifest length fits a file offset"),
                }
            })
            .collect()
    }

    /// What this index is built from.
    #[must_use]
    pub const fn binding(&self) -> &IndexBinding {
        &self.binding
    }

    /// The directories and files of this index.
    #[must_use]
    pub const fn paths(&self) -> &SpacePaths {
        &self.paths
    }

    /// An empty base store has no referenced segments. Use the base sequence
    /// to keep its segment distinct from cached descriptors of earlier bases.
    pub fn number_base_segment(&mut self, sequence: u64) {
        if self.chain.is_none() {
            self.next_segment = sequence;
        }
    }

    /// Read and validate one published chunk into a reused recovery buffer.
    pub fn read_chunk<'b>(
        &self,
        pointer: ChunkPointer,
        buffer: &'b mut Vec<u8>,
    ) -> Result<SealedChunk<'b>, VectorIndexError> {
        let segment = pointer.segment();
        let file = self
            .segments
            .get(&segment)
            .ok_or(VectorIndexError::UnpublishedSegment { segment })?;
        Ok(chunks::read_chunk(file, pointer, buffer)?)
    }

    /// Start a new chunk segment after every segment this index has used.
    pub fn chunk_writer(&mut self) -> Result<ChunkSegmentWriter, VectorIndexError> {
        let sequence = self.next_segment;
        let writer =
            ChunkSegmentWriter::create(&self.paths, self.binding.identity().space(), sequence)?;
        self.next_segment = sequence
            .checked_add(1)
            .ok_or(VectorIndexError::SequenceExhausted)?;
        Ok(writer)
    }

    /// Publish a base or a delta atomically.
    ///
    /// Every segment with added chunks is checked and synced first. A base
    /// retires all older manifests. A delta keeps its base and earlier deltas.
    ///
    /// # Errors
    /// A manifest bound elsewhere, one whose sequence does not follow the
    /// published one, an invalid delta, an invalid published extent, or an I/O
    /// failure. After a failure the published view is the previous one or the
    /// new one; the next [`Self::open`] says which.
    pub fn publish(&mut self, manifest: Manifest) -> Result<(), VectorIndexError> {
        self.publish_inner(manifest, true, |_| Ok(()))
    }

    /// Publish a replacement while its predecessor is still pinned.
    pub fn publish_retaining_history(
        &mut self,
        manifest: Manifest,
    ) -> Result<(), VectorIndexError> {
        self.publish_inner(manifest, false, |_| Ok(()))
    }

    #[cfg(test)]
    fn publish_with(
        &mut self,
        manifest: Manifest,
        reached: impl FnMut(PublishStep) -> io::Result<()>,
    ) -> Result<(), VectorIndexError> {
        self.publish_inner(manifest, true, reached)
    }

    fn publish_inner(
        &mut self,
        manifest: Manifest,
        retire: bool,
        mut reached: impl FnMut(PublishStep) -> io::Result<()>,
    ) -> Result<(), VectorIndexError> {
        if !manifest.is_bound_to(&self.binding) {
            return Err(VectorIndexError::ForeignManifest);
        }
        let sequence = manifest.sequence();
        self.check_publish(&manifest)?;
        let is_base = manifest.kind() == ManifestKind::Base;
        let space = self.binding.identity().space();
        let mut segments = HashMap::new();
        for (segment, pointers) in by_segment(manifest.added()) {
            let file = match chunks::open_segment(&self.paths, space, segment, false) {
                Err(ChunkError::Io(error)) if error.kind() == io::ErrorKind::NotFound => {
                    return Err(VectorIndexError::MissingSegment { segment });
                }
                opened => opened?,
            };
            chunks::published_end(segment, &pointers, file.metadata()?.len())?;
            file.sync_all()?;
            segments.insert(segment, file);
        }
        reached(PublishStep::ChunksSynced)?;

        let staging = self.paths.memory_ivf_manifest_staging(sequence);
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&staging)?;
        file.write_all(manifest.as_bytes())?;
        reached(PublishStep::StagingWritten)?;
        file.sync_all()?;
        drop(file);
        reached(PublishStep::StagingSynced)?;

        match fs::hard_link(&staging, self.paths.memory_ivf_manifest(sequence)) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                remove_if_present(&staging)?;
                return Err(VectorIndexError::Conflict { sequence });
            }
            Err(error) => return Err(error.into()),
        }
        reached(PublishStep::Linked)?;
        sync_directory(&self.paths.memory_ivf())?;
        reached(PublishStep::DirectorySynced)?;

        remove_if_present(&staging)?;
        if is_base && retire {
            retire_manifests_before(&self.paths, sequence)?;
        }
        sync_directory(&self.paths.memory_ivf())?;
        reached(PublishStep::Retired)?;
        let chain = match &mut self.chain {
            Some(chain) if !is_base => {
                chain
                    .apply(manifest)
                    .expect("checked delta before publishing");
                chain
            }
            slot => {
                slot.insert(ManifestChain::new(manifest).expect("checked base before publishing"))
            }
        };
        self.segments.retain(|segment, _| {
            chain
                .chunks()
                .binary_search_by_key(segment, |pointer| pointer.segment())
                .is_ok()
        });
        for (segment, file) in segments {
            self.segments.entry(segment).or_insert(file);
        }
        Ok(())
    }

    fn check_publish(&self, manifest: &Manifest) -> Result<(), VectorIndexError> {
        match manifest.kind() {
            ManifestKind::Base => {
                if let Some(chain) = &self.chain {
                    if manifest.sequence() <= chain.sequence() {
                        return Err(VectorIndexError::StaleSequence {
                            published: chain.sequence(),
                            offered: manifest.sequence(),
                        });
                    }
                }
                Ok(())
            }
            ManifestKind::Delta { base } => {
                let chain = self.chain.as_ref().ok_or(VectorIndexError::ForeignBase {
                    base,
                    expected: None,
                })?;
                match chain.next_kind() {
                    ManifestKind::Base => return Err(VectorIndexError::RebaseDue),
                    ManifestKind::Delta { base: expected } if base != expected => {
                        return Err(VectorIndexError::ForeignBase {
                            base,
                            expected: Some(expected),
                        });
                    }
                    ManifestKind::Delta { .. } => {}
                }
                chain
                    .check_apply(manifest)
                    .map_err(|source| VectorIndexError::Manifest {
                        sequence: manifest.sequence(),
                        source,
                    })
            }
        }
    }

    /// The path of a segment named by the published view, for the shard
    /// reader to open as a [`PageFile`](crate::page_source::PageFile).
    ///
    /// Recall reads chunks only through [`ChunkPointer::extent`], a page
    /// source and [`ChunkPointer::accept`].
    ///
    /// # Errors
    /// [`VectorIndexError::UnpublishedSegment`] if the view does not name
    /// the segment.
    pub fn segment_path(&self, segment: u64) -> Result<PathBuf, VectorIndexError> {
        if !self.segments.contains_key(&segment) {
            return Err(VectorIndexError::UnpublishedSegment { segment });
        }
        Ok(self.paths.memory_ivf_chunk_segment(segment))
    }

    /// The build seat's sequential input for compaction and rebuild.
    #[must_use]
    pub fn compaction_input(&self) -> CompactionInput<'_> {
        CompactionInput { store: self }
    }

    /// Remove a chunk segment the published view no longer names.
    ///
    /// Returns whether a file was removed; the directory is synced either way.
    /// The caller retires a segment only after no reader holds a pointer into
    /// it.
    pub fn retire_segment(&mut self, segment: u64) -> Result<bool, VectorIndexError> {
        if self.segments.contains_key(&segment) {
            return Err(VectorIndexError::SegmentInUse { segment });
        }
        let removed = remove_if_present(&self.paths.memory_ivf_chunk_segment(segment))?;
        sync_directory(&self.paths.memory_ivf_chunks())?;
        Ok(removed)
    }
}

/// The build seat's sequential input for compaction and rebuild. Recall reads
/// chunks through [`ChunkPointer::extent`] and a page source.
pub struct CompactionInput<'s> {
    store: &'s VectorIndexStore,
}

impl CompactionInput<'_> {
    /// Read a chunk with a blocking pread into the reusable `buffer` and check
    /// it against its pointer. For compaction and rebuild only.
    pub fn read_chunk<'b>(
        &self,
        pointer: ChunkPointer,
        buffer: &'b mut Vec<u8>,
    ) -> Result<SealedChunk<'b>, VectorIndexError> {
        self.store.read_chunk(pointer, buffer)
    }
}

/// Chunk pointers grouped by segment.
fn by_segment(chunks: &[ChunkPointer]) -> HashMap<u64, Vec<ChunkPointer>> {
    let mut groups: HashMap<u64, Vec<ChunkPointer>> = HashMap::new();
    for pointer in chunks {
        groups.entry(pointer.segment()).or_default().push(*pointer);
    }
    groups
}

fn newest_manifest(paths: &SpacePaths) -> io::Result<Option<u64>> {
    let entries = match fs::read_dir(paths.memory_ivf()) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut newest = None;
    for entry in entries {
        if let MemoryIvfEntry::Manifest(sequence) = memory_ivf_entry(&entry?.file_name()) {
            newest = Some(newest.map_or(sequence, |older: u64| older.max(sequence)));
        }
    }
    Ok(newest)
}

fn open_chain(
    paths: &SpacePaths,
    binding: &IndexBinding,
    sequences: &[u64],
) -> Result<Option<ManifestChain>, VectorIndexError> {
    let Some((&sequence, older)) = sequences.split_last() else {
        return Ok(None);
    };
    let newest = read_manifest(paths, sequence, binding)?;
    let ManifestKind::Delta { base } = newest.kind() else {
        return start_chain(newest).map(Some);
    };
    let mut chain = start_chain(read_manifest(paths, base, binding)?)?;
    let first_delta = older.partition_point(|&sequence| sequence <= base);
    for &sequence in &older[first_delta..] {
        apply_to_chain(&mut chain, read_manifest(paths, sequence, binding)?)?;
    }
    apply_to_chain(&mut chain, newest)?;
    Ok(Some(chain))
}

fn start_chain(base: Manifest) -> Result<ManifestChain, VectorIndexError> {
    let sequence = base.sequence();
    ManifestChain::new(base).map_err(|source| VectorIndexError::Manifest { sequence, source })
}

fn apply_to_chain(chain: &mut ManifestChain, delta: Manifest) -> Result<(), VectorIndexError> {
    let sequence = delta.sequence();
    chain
        .apply(delta)
        .map_err(|source| VectorIndexError::Manifest { sequence, source })
}

fn read_manifest(
    paths: &SpacePaths,
    sequence: u64,
    binding: &IndexBinding,
) -> Result<Manifest, VectorIndexError> {
    let bytes = fs::read(paths.memory_ivf_manifest(sequence))?;
    manifest::decode_named(sequence, bytes, binding)
        .map_err(|source| VectorIndexError::Manifest { sequence, source })
}

fn retire_manifests_before(paths: &SpacePaths, sequence: u64) -> io::Result<()> {
    let mut older = Vec::new();
    for entry in fs::read_dir(paths.memory_ivf())? {
        if let MemoryIvfEntry::Manifest(found) = memory_ivf_entry(&entry?.file_name()) {
            if found < sequence {
                older.push(found);
            }
        }
    }
    older.sort_unstable();
    for sequence in older.into_iter().rev() {
        remove_if_present(&paths.memory_ivf_manifest(sequence))?;
    }
    Ok(())
}

fn remove_if_present(path: &Path) -> io::Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

/// Create `path` and any missing parent, syncing each parent whose entries
/// changed, so the directory survives a crash once this returns.
fn create_dir_durable(path: &Path) -> io::Result<()> {
    if fs::metadata(path).is_ok_and(|metadata| metadata.is_dir()) {
        return Ok(());
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "directory has no parent"))?;
    create_dir_durable(parent)?;
    match fs::create_dir(path) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => {}
        Err(error) => return Err(error),
    }
    sync_directory(parent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::{FRAME_LEN_BYTES, FRAME_NONCE_BYTES};
    use crate::namespace_catalog::NamespaceUuid;
    use crate::{GenerationFileIdentity, SpaceIdentity};
    use proptest::prelude::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::os::unix::fs::FileExt;

    struct Fixture {
        _dir: tempfile::TempDir,
        paths: SpacePaths,
        binding: IndexBinding,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let space = brain_core::SpaceId(uuid::Uuid::new_v4());
        let paths = SpacePaths::at(dir.path(), space);
        paths.ensure_dirs().unwrap();
        let identity =
            SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::new_v4()).unwrap();
        Fixture {
            _dir: dir,
            paths,
            binding: IndexBinding::new(identity, GenerationFileIdentity::mint(), [7; 16]),
        }
    }

    impl Fixture {
        fn open(&self) -> VectorIndexStore {
            VectorIndexStore::open(self.paths.clone(), self.binding).unwrap()
        }
    }

    fn manifest(
        sequence: u64,
        binding: IndexBinding,
        chunks: Vec<ChunkPointer>,
        payload: &[u8],
    ) -> Manifest {
        ManifestDraft::base(sequence, binding, chunks)
            .unwrap()
            .finish(&[sequence as u8; FRAME_NONCE_BYTES], payload)
            .unwrap()
    }

    fn delta(
        sequence: u64,
        base: u64,
        binding: IndexBinding,
        added: Vec<ChunkPointer>,
        retired: Vec<ChunkPointer>,
        payload: &[u8],
    ) -> Manifest {
        ManifestDraft::delta(sequence, base, binding, added, retired)
            .unwrap()
            .finish(&[sequence as u8; FRAME_NONCE_BYTES], payload)
            .unwrap()
    }

    fn write_chunk(store: &mut VectorIndexStore, payload: &[u8]) -> ChunkPointer {
        store
            .chunk_writer()
            .unwrap()
            .append(&[1; FRAME_NONCE_BYTES], payload)
            .unwrap()
    }

    fn sealed_of(store: &VectorIndexStore, pointer: ChunkPointer) -> Vec<u8> {
        let mut buffer = Vec::new();
        store
            .compaction_input()
            .read_chunk(pointer, &mut buffer)
            .unwrap()
            .sealed()
            .to_vec()
    }

    fn crash_at(step: PublishStep) -> impl FnMut(PublishStep) -> io::Result<()> {
        move |reached| {
            if reached == step {
                Err(io::Error::other("simulated crash"))
            } else {
                Ok(())
            }
        }
    }

    /// A publication interrupted while its manifest is being written leaves
    /// the previous manifest published, and the next open removes the torn
    /// staging file.
    #[test]
    fn a_torn_manifest_publish_leaves_the_previous_manifest() {
        let fixture = fixture();
        let mut store = fixture.open();
        let mut writer = store.chunk_writer().unwrap();
        let chunk = writer.append(&[1; FRAME_NONCE_BYTES], b"codes").unwrap();
        let first = manifest(1, fixture.binding, vec![chunk], b"first");
        store.publish(first.clone()).unwrap();

        let second = manifest(2, fixture.binding, vec![chunk], b"second");
        let staging = fixture.paths.memory_ivf_manifest_staging(2);
        assert!(store
            .publish_with(second.clone(), crash_at(PublishStep::StagingWritten))
            .is_err());
        drop(store);
        // A write that reached the disk only in part.
        fs::write(&staging, &second.as_bytes()[..second.as_bytes().len() / 2]).unwrap();

        let reopened = fixture.open();
        assert_eq!(
            reopened.chain().unwrap(),
            &ManifestChain::new(first).unwrap()
        );
        assert!(!staging.exists());
        assert_eq!(sealed_of(&reopened, chunk), b"codes");
    }

    /// Chunks appended after the last publication, whole or torn, belong to no
    /// manifest: opening cuts them off and removes segments nothing names.
    #[test]
    fn a_chunk_past_the_published_manifest_is_ignored() {
        let fixture = fixture();
        let mut store = fixture.open();
        let mut writer = store.chunk_writer().unwrap();
        let published = writer
            .append(&[1; FRAME_NONCE_BYTES], b"published")
            .unwrap();
        store
            .publish(manifest(1, fixture.binding, vec![published], b"payload"))
            .unwrap();
        let unpublished = writer
            .append(&[2; FRAME_NONCE_BYTES], b"unpublished")
            .unwrap();
        writer.sync().unwrap();
        let segment = fixture.paths.memory_ivf_chunk_segment(writer.sequence());
        let mut torn = OpenOptions::new().append(true).open(&segment).unwrap();
        torn.write_all(&[0xAB; CHUNK_FRAMING_BYTES / 2]).unwrap();
        let mut orphan = store.chunk_writer().unwrap();
        orphan.append(&[3; FRAME_NONCE_BYTES], b"orphan").unwrap();
        orphan.sync().unwrap();
        let orphan_path = fixture.paths.memory_ivf_chunk_segment(orphan.sequence());
        drop((store, writer, orphan, torn));

        let reopened = fixture.open();
        assert_eq!(reopened.chain().unwrap().chunks(), &[published]);
        assert_eq!(
            fs::metadata(&segment).unwrap().len(),
            published.end().unwrap()
        );
        assert!(!orphan_path.exists());
        assert_eq!(sealed_of(&reopened, published), b"published");
        let mut buffer = Vec::new();
        assert!(reopened
            .compaction_input()
            .read_chunk(unpublished, &mut buffer)
            .is_err());
        drop(reopened);

        // Recovery is idempotent: a second open changes nothing.
        let again = fixture.open();
        assert_eq!(
            fs::metadata(&segment).unwrap().len(),
            published.end().unwrap()
        );
        assert_eq!(sealed_of(&again, published), b"published");
    }

    #[test]
    fn opening_an_index_reads_no_chunk_it_does_not_serve() {
        let fixture = fixture();
        let mut store = fixture.open();
        let mut writer = store.chunk_writer().unwrap();
        let payloads = [b"first", b"other", b"third"];
        let [first, middle, last] =
            payloads.map(|sealed| writer.append(&[1; FRAME_NONCE_BYTES], sealed).unwrap());
        store
            .publish(manifest(
                1,
                fixture.binding,
                vec![first, middle, last],
                b"p",
            ))
            .unwrap();
        let path = store.segment_path(middle.segment()).unwrap();
        drop((store, writer));

        let file = OpenOptions::new().write(true).open(path).unwrap();
        file.write_all_at(
            &[u8::MAX; FRAME_LEN_BYTES + 1],
            middle.offset() + FRAME_NONCE_BYTES as u64,
        )
        .unwrap();
        file.sync_all().unwrap();

        let reopened = fixture.open();
        assert_eq!(sealed_of(&reopened, first), payloads[0]);
        assert_eq!(sealed_of(&reopened, last), payloads[2]);
        let mut buffer = Vec::new();
        assert!(matches!(
            reopened.compaction_input().read_chunk(middle, &mut buffer),
            Err(VectorIndexError::Chunk(ChunkError::Checksum { segment, offset }))
                if segment == middle.segment() && offset == middle.offset()
        ));
    }

    #[cfg(not(miri))]
    #[test]
    fn a_chunk_read_through_its_extent_is_checked_against_its_pointer() {
        use crate::page_source::{PageFile, PageSource};

        let fixture = fixture();
        let mut store = fixture.open();
        let mut writer = store.chunk_writer().unwrap();
        let payloads = [b"first", b"other"];
        let pointers =
            payloads.map(|sealed| writer.append(&[1; FRAME_NONCE_BYTES], sealed).unwrap());
        store
            .publish(manifest(1, fixture.binding, pointers.to_vec(), b"p"))
            .unwrap();
        let path = store.segment_path(pointers[0].segment()).unwrap();
        let unpublished = store.chunk_writer().unwrap().sequence();
        assert!(matches!(
            store.segment_path(unpublished),
            Err(VectorIndexError::UnpublishedSegment { segment }) if segment == unpublished
        ));

        glommio::LocalExecutorBuilder::default()
            .name("vector-index-read-test")
            .spawn(move || async move {
                let reader = PageFile::open(&path).await.unwrap();
                let extents = pointers.map(|pointer| pointer.extent().unwrap());
                let pages = reader.read_batch(&extents).await.unwrap();
                assert_eq!(pages.len(), pointers.len());
                for ((pointer, sealed), page) in pointers.into_iter().zip(payloads).zip(&pages) {
                    assert_eq!(pointer.accept(page).unwrap().sealed(), sealed);
                }

                let mut damaged = pages[0].to_vec();
                damaged[CHUNK_FRAMING_BYTES] ^= 1;
                assert!(matches!(
                    pointers[0].accept(&damaged),
                    Err(ChunkError::Checksum { .. })
                ));
                assert!(matches!(
                    pointers[0].accept(&pages[1]),
                    Err(ChunkError::Checksum { .. })
                ));
                drop(pages);
                reader.close().await.unwrap();
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// An index answers only for the generation, records file and model it was
    /// built from; opening it for anything else refuses, naming the field.
    #[test]
    fn a_manifest_bound_to_other_records_refuses_to_open() {
        let fixture = fixture();
        let mut store = fixture.open();
        store
            .publish(manifest(1, fixture.binding, Vec::new(), b"payload"))
            .unwrap();
        drop(store);

        let identity = fixture.binding.identity();
        let other_generation =
            SpaceIdentity::new(identity.namespace(), identity.space(), uuid::Uuid::new_v4())
                .unwrap();
        let records = GenerationFileIdentity::mint();
        for (binding, field) in [
            (
                IndexBinding::new(identity, records, [7; 16]),
                BindingField::Records,
            ),
            (
                IndexBinding::new(other_generation, records, [7; 16]),
                BindingField::Generation,
            ),
        ] {
            let refused = VectorIndexStore::open(fixture.paths.clone(), binding).unwrap_err();
            assert!(
                matches!(
                    refused,
                    VectorIndexError::Manifest {
                        source: ManifestError::ForeignBinding(found),
                        ..
                    } if found == field
                ),
                "{refused:?}"
            );
        }
        assert!(fixture.open().chain().is_some());
    }

    /// A model change also unbinds the index, and a refused index can be
    /// discarded so the next open starts empty.
    #[test]
    fn a_manifest_for_another_model_refuses_to_open_until_discarded() {
        let fixture = fixture();
        let mut store = fixture.open();
        store
            .publish(manifest(1, fixture.binding, Vec::new(), b"payload"))
            .unwrap();
        drop(store);
        let binding = IndexBinding::new(
            fixture.binding.identity(),
            GenerationFileIdentity::mint(),
            [8; 16],
        );
        assert!(VectorIndexStore::open(fixture.paths.clone(), binding).is_err());
        VectorIndexStore::discard(&fixture.paths).unwrap();
        let empty = VectorIndexStore::open(fixture.paths.clone(), binding).unwrap();
        assert!(empty.chain().is_none());
    }

    /// Publications are ordered: a manifest that does not follow the published
    /// one, or one built for another binding, is refused and changes nothing.
    #[test]
    fn a_publish_refuses_a_manifest_that_does_not_follow_the_published_one() {
        let fixture = fixture();
        let mut store = fixture.open();
        let first = manifest(2, fixture.binding, Vec::new(), b"payload");
        store.publish(first.clone()).unwrap();
        for sequence in [1, 2] {
            let refused = store
                .publish(manifest(sequence, fixture.binding, Vec::new(), b"later"))
                .unwrap_err();
            assert!(matches!(refused, VectorIndexError::StaleSequence { .. }));
        }
        let foreign = IndexBinding::new(
            fixture.binding.identity(),
            GenerationFileIdentity::mint(),
            [7; 16],
        );
        assert!(matches!(
            store.publish(manifest(3, foreign, Vec::new(), b"x")),
            Err(VectorIndexError::ForeignManifest)
        ));
        drop(store);
        assert_eq!(
            fixture.open().chain().unwrap(),
            &ManifestChain::new(first).unwrap()
        );
    }

    /// A segment the published manifest names cannot be retired; one it no
    /// longer names can.
    #[test]
    fn only_a_segment_no_published_manifest_names_can_be_retired() {
        let fixture = fixture();
        let mut store = fixture.open();
        let mut old = store.chunk_writer().unwrap();
        let old_chunk = old.append(&[1; FRAME_NONCE_BYTES], b"old").unwrap();
        store
            .publish(manifest(1, fixture.binding, vec![old_chunk], b"p"))
            .unwrap();
        assert!(matches!(
            store.retire_segment(old.sequence()),
            Err(VectorIndexError::SegmentInUse { .. })
        ));
        let mut new = store.chunk_writer().unwrap();
        let new_chunk = new.append(&[2; FRAME_NONCE_BYTES], b"new").unwrap();
        store
            .publish(delta(
                2,
                1,
                fixture.binding,
                vec![new_chunk],
                vec![old_chunk],
                b"p",
            ))
            .unwrap();
        let path = fixture.paths.memory_ivf_chunk_segment(old.sequence());
        assert!(path.exists());
        assert!(store.retire_segment(old.sequence()).unwrap());
        assert!(!path.exists());
        drop(store);
        assert_eq!(fixture.open().chain().unwrap().chunks(), &[new_chunk]);
    }

    #[test]
    fn a_manifest_delta_names_only_what_changed() {
        let fixture = fixture();
        let mut store = fixture.open();
        let a = write_chunk(&mut store, b"a");
        let b = write_chunk(&mut store, b"b");
        let c = write_chunk(&mut store, b"c");
        let base = manifest(1, fixture.binding, vec![a, b], b"all lists");
        store.publish(base.clone()).unwrap();
        let payload = b"changed list";
        let change = delta(2, 1, fixture.binding, vec![c], vec![a], payload);
        store.publish(change.clone()).unwrap();

        let stored = fs::read(fixture.paths.memory_ivf_manifest(2)).unwrap();
        let read = Manifest::decode(stored, &fixture.binding).unwrap();
        assert_eq!(read.added(), &[c]);
        assert_eq!(read.retired(), &[a]);
        let empty_base_bytes = manifest(1, fixture.binding, Vec::new(), b"")
            .as_bytes()
            .len();
        assert_eq!(
            read.as_bytes().len(),
            empty_base_bytes + size_of::<u32>() + 2 * CHUNK_POINTER_BYTES + payload.len()
        );
        let published = store.chain().unwrap().clone();
        assert_eq!(published.base(), &base);
        assert_eq!(published.deltas(), &[change]);
        assert_eq!(published.chunks(), &[b, c]);
        drop(store);
        let reopened = fixture.open();
        assert_eq!(reopened.chain(), Some(&published));
        assert!(!fixture.paths.memory_ivf_chunk_segment(a.segment()).exists());
    }

    #[cfg(not(miri))]
    #[test]
    fn loading_reads_the_base_and_its_deltas_in_one_batch() {
        use crate::page_source::{PageFile, PageSource};
        use futures_lite::future::zip;

        async fn read(file: &PageFile, plan: &ManifestRead) -> (u64, Vec<u8>) {
            let pages = file.read_batch(&[plan.extent()]).await.unwrap();
            assert_eq!(pages.len(), 1);
            (plan.sequence(), pages[0].to_vec())
        }

        let fixture = fixture();
        let mut store = fixture.open();
        assert!(store.load_plan().is_empty());
        let a = write_chunk(&mut store, b"a");
        let b = write_chunk(&mut store, b"b");
        let c = write_chunk(&mut store, b"c");
        let d = write_chunk(&mut store, b"d");
        store
            .publish(manifest(1, fixture.binding, vec![a, b], b"lists"))
            .unwrap();
        store
            .publish(delta(3, 1, fixture.binding, vec![c], vec![], b"c"))
            .unwrap();
        store
            .publish(delta(5, 1, fixture.binding, vec![d], vec![a], b"d"))
            .unwrap();
        let plan = store.load_plan();
        assert_eq!(
            plan.iter().map(ManifestRead::sequence).collect::<Vec<_>>(),
            [1, 3, 5]
        );
        for (read, manifest) in plan.iter().zip(store.chain().unwrap().manifests()) {
            assert_eq!(
                read.path(),
                fixture.paths.memory_ivf_manifest(manifest.sequence())
            );
            assert_eq!(read.extent().offset(), 0);
            assert_eq!(read.extent().len().get(), manifest.as_bytes().len());
        }
        let [base, first, second]: [ManifestRead; 3] = plan.try_into().unwrap();
        let reads = glommio::LocalExecutorBuilder::default()
            .name("vector-manifest-read-test")
            .spawn(move || async move {
                let (base_file, (first_file, second_file)) = zip(
                    PageFile::open(base.path()),
                    zip(PageFile::open(first.path()), PageFile::open(second.path())),
                )
                .await;
                let (base_file, first_file, second_file) = (
                    base_file.unwrap(),
                    first_file.unwrap(),
                    second_file.unwrap(),
                );
                let (base, (first, second)) = zip(
                    read(&base_file, &base),
                    zip(read(&first_file, &first), read(&second_file, &second)),
                )
                .await;
                base_file.close().await.unwrap();
                first_file.close().await.unwrap();
                second_file.close().await.unwrap();
                vec![second, base, first]
            })
            .unwrap()
            .join()
            .unwrap();

        let published = store.chain().unwrap().clone();
        drop(store);
        VectorIndexStore::discard(&fixture.paths).unwrap();
        assert_eq!(
            ManifestChain::decode(reads, &fixture.binding).unwrap(),
            published
        );
    }

    #[test]
    fn a_crash_mid_delta_publish_leaves_the_previous_view() {
        for step in CRASHES {
            let fixture = fixture();
            let mut store = fixture.open();
            let a = write_chunk(&mut store, b"a");
            let b = write_chunk(&mut store, b"b");
            let c = write_chunk(&mut store, b"c");
            let d = write_chunk(&mut store, b"d");
            store
                .publish(manifest(1, fixture.binding, vec![a, b], b"lists"))
                .unwrap();
            store
                .publish(delta(2, 1, fixture.binding, vec![c], vec![], b"c"))
                .unwrap();
            let mut expected = store.chain().unwrap().clone();
            let change = delta(3, 1, fixture.binding, vec![d], vec![a], b"d");
            assert!(store.publish_with(change.clone(), crash_at(step)).is_err());
            drop(store);
            if matches!(
                step,
                PublishStep::Linked | PublishStep::DirectorySynced | PublishStep::Retired
            ) {
                expected.apply(change).unwrap();
            }

            let reopened = fixture.open();
            assert_eq!(reopened.chain(), Some(&expected), "{step:?}");
            for pointer in expected.chunks() {
                let _ = sealed_of(&reopened, *pointer);
            }
            assert!(fixture.paths.memory_ivf_manifest(1).is_file());
            assert!(!fixture.paths.memory_ivf_manifest_staging(3).exists());
        }
    }

    #[cfg(not(miri))]
    fn crash_store(root: &Path) -> (SpacePaths, IndexBinding) {
        let space = brain_core::SpaceId(uuid::Uuid::from_bytes([1; 16]));
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([2; 16]),
            space,
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let records = GenerationFileIdentity::new([4; 16]).unwrap();
        (
            SpacePaths::at(root, space),
            IndexBinding::new(identity, records, [5; 16]),
        )
    }

    #[cfg(not(miri))]
    const DELTA_CRASH_ROOT: &str = "BRAIN_VECTOR_DELTA_CRASH_ROOT";
    #[cfg(not(miri))]
    const DELTA_CRASH_STEP: &str = "BRAIN_VECTOR_DELTA_CRASH_STEP";

    #[cfg(not(miri))]
    #[test]
    #[ignore = "spawned by the manifest recovery test"]
    fn publish_delta_until_killed() {
        let Some(root) = std::env::var_os(DELTA_CRASH_ROOT) else {
            return;
        };
        let cut = CRASHES[std::env::var(DELTA_CRASH_STEP)
            .unwrap()
            .parse::<usize>()
            .unwrap()];
        let (paths, binding) = crash_store(Path::new(&root));
        paths.ensure_dirs().unwrap();
        let mut store = VectorIndexStore::open(paths, binding).unwrap();
        let removed = write_chunk(&mut store, b"replaced");
        let kept = write_chunk(&mut store, b"kept");
        store
            .publish(manifest(1, binding, vec![removed, kept], b"base"))
            .unwrap();
        let first = write_chunk(&mut store, b"first delta");
        store
            .publish(delta(2, 1, binding, vec![first], vec![], b"first delta"))
            .unwrap();
        let second = write_chunk(&mut store, b"second delta");
        let change = delta(3, 1, binding, vec![second], vec![removed], b"second delta");
        store
            .publish_with(change, |step| {
                if step == cut {
                    // SAFETY: raise signals only this child. SIGKILL cannot be caught.
                    unsafe { libc::raise(libc::SIGKILL) };
                    panic!("SIGKILL did not stop the publisher at {cut:?}");
                }
                Ok(())
            })
            .unwrap();
        panic!("publisher passed {cut:?} without stopping");
    }

    #[cfg(not(miri))]
    #[test]
    fn vector_manifest_recovery_after_a_killed_delta_publisher() {
        use std::os::unix::process::ExitStatusExt;
        use std::process::Command;

        for (cut, step) in CRASHES.into_iter().enumerate() {
            let dir = tempfile::tempdir().unwrap();
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--ignored",
                    "--exact",
                    "vector_index::tests::publish_delta_until_killed",
                    "--nocapture",
                ])
                .env(DELTA_CRASH_ROOT, dir.path())
                .env(DELTA_CRASH_STEP, cut.to_string())
                .output()
                .unwrap();
            assert_eq!(
                output.status.signal(),
                Some(libc::SIGKILL),
                "publisher at {step:?}: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let (paths, binding) = crash_store(dir.path());
            let linked = matches!(
                step,
                PublishStep::Linked | PublishStep::DirectorySynced | PublishStep::Retired
            );
            let (sequence, payloads): (u64, [&[u8]; 3]) = if linked {
                (3, [b"kept", b"first delta", b"second delta"])
            } else {
                (2, [b"replaced", b"kept", b"first delta"])
            };
            for _ in 0..2 {
                let recovered = VectorIndexStore::open(paths.clone(), binding).unwrap();
                let chain = recovered.chain().unwrap();
                assert_eq!(chain.base().sequence(), 1, "{step:?}");
                assert_eq!(chain.sequence(), sequence, "{step:?}");
                let found: Vec<_> = chain
                    .chunks()
                    .iter()
                    .map(|&pointer| sealed_of(&recovered, pointer))
                    .collect();
                assert_eq!(found, payloads.map(<[u8]>::to_vec), "{step:?}");
                assert!(!paths.memory_ivf_manifest_staging(3).exists(), "{step:?}");
                assert_eq!(
                    fs::read_dir(paths.memory_ivf_chunks()).unwrap().count(),
                    payloads.len(),
                    "{step:?}"
                );
            }
        }
    }

    #[test]
    fn a_delta_past_the_rebase_point_is_refused() {
        let fixture = fixture();
        let mut store = fixture.open();
        let first = delta(2, 1, fixture.binding, vec![], vec![], b"first");
        let second = delta(3, 1, fixture.binding, vec![], vec![], b"second");
        let empty = manifest(1, fixture.binding, vec![], b"");
        let base_len = first.as_bytes().len() + second.as_bytes().len();
        let payload = vec![0; base_len - empty.as_bytes().len()];
        store
            .publish(manifest(1, fixture.binding, vec![], &payload))
            .unwrap();
        for change in [first, second] {
            assert_eq!(
                store.chain().unwrap().next_kind(),
                ManifestKind::Delta { base: 1 }
            );
            store.publish(change).unwrap();
        }
        let chain = store.chain().unwrap();
        assert_eq!(chain.delta_bytes(), chain.base_bytes());
        assert_eq!(chain.next_kind(), ManifestKind::Base);
        assert!(matches!(
            store.publish(delta(4, 1, fixture.binding, vec![], vec![], b"next")),
            Err(VectorIndexError::RebaseDue)
        ));
        assert!(!fixture.paths.memory_ivf_manifest_staging(4).exists());

        let base = manifest(4, fixture.binding, vec![], b"rebased");
        store.publish(base.clone()).unwrap();
        assert_eq!(store.chain().unwrap(), &ManifestChain::new(base).unwrap());
        let sequences: Vec<_> = fs::read_dir(fixture.paths.memory_ivf())
            .unwrap()
            .filter_map(
                |entry| match memory_ivf_entry(&entry.unwrap().file_name()) {
                    MemoryIvfEntry::Manifest(sequence) => Some(sequence),
                    MemoryIvfEntry::Chunks => None,
                    other => panic!("unexpected index entry: {other:?}"),
                },
            )
            .collect();
        assert_eq!(sequences, [4]);
    }

    #[test]
    fn a_delta_for_another_base_is_refused() {
        let fixture = fixture();
        let mut store = fixture.open();
        let change = delta(3, 1, fixture.binding, vec![], vec![], b"change");
        assert!(matches!(
            store.publish(change.clone()),
            Err(VectorIndexError::ForeignBase {
                base: 1,
                expected: None
            })
        ));
        store
            .publish(manifest(2, fixture.binding, vec![], b"base"))
            .unwrap();
        assert!(matches!(
            store.publish(change),
            Err(VectorIndexError::ForeignBase {
                base: 1,
                expected: Some(2)
            })
        ));
        assert!(!fixture.paths.memory_ivf_manifest(3).exists());
        assert!(!fixture.paths.memory_ivf_manifest_staging(3).exists());
    }

    #[test]
    fn opening_requires_an_intact_base_and_only_its_own_deltas() {
        let fixture = fixture();
        let mut store = fixture.open();
        let base = manifest(2, fixture.binding, vec![], b"base");
        store.publish(base.clone()).unwrap();
        store
            .publish(delta(5, 2, fixture.binding, vec![], vec![], b"delta"))
            .unwrap();
        drop(store);
        let base_path = fixture.paths.memory_ivf_manifest(2);
        fs::remove_file(&base_path).unwrap();
        assert!(VectorIndexStore::open(fixture.paths.clone(), fixture.binding).is_err());
        let mut damaged = base.as_bytes().to_vec();
        damaged[0] ^= 1;
        fs::write(&base_path, damaged).unwrap();
        assert!(matches!(
            VectorIndexStore::open(fixture.paths.clone(), fixture.binding),
            Err(VectorIndexError::Manifest {
                sequence: 2,
                source: ManifestError::Checksum,
            })
        ));
        fs::write(&base_path, base.as_bytes()).unwrap();

        let intervening = fixture.paths.memory_ivf_manifest(3);
        for wrong in [
            manifest(3, fixture.binding, vec![], b"unrelated base"),
            delta(3, 1, fixture.binding, vec![], vec![], b"unrelated delta"),
        ] {
            fs::write(&intervening, wrong.as_bytes()).unwrap();
            assert!(matches!(
                VectorIndexStore::open(fixture.paths.clone(), fixture.binding),
                Err(VectorIndexError::Manifest {
                    sequence: 3,
                    source: ManifestError::ForeignBase { expected: 2, .. },
                })
            ));
            assert!(intervening.is_file());
        }
        fs::remove_file(intervening).unwrap();
        assert_eq!(fixture.open().chain().unwrap().sequence(), 5);
    }

    /// Every point at which a publication can be interrupted, in order. The
    /// crash property also draws one index past these for a torn staging
    /// write and one more for an uninterrupted publication.
    const CRASHES: [PublishStep; 6] = [
        PublishStep::ChunksSynced,
        PublishStep::StagingWritten,
        PublishStep::StagingSynced,
        PublishStep::Linked,
        PublishStep::DirectorySynced,
        PublishStep::Retired,
    ];

    fn chunk_payloads() -> impl Strategy<Value = Vec<Vec<u8>>> {
        prop::collection::vec(prop::collection::vec(any::<u8>(), 0..64), 1..4)
    }

    proptest! {
        #[test]
        fn a_chain_holds_exactly_the_chunks_its_manifests_added_and_did_not_retire(
            changes in prop::collection::vec((any::<bool>(), any::<prop::sample::Index>()), 1..16),
        ) {
            let fixture = fixture();
            let mut store = fixture.open();
            let mut model = BTreeSet::new();
            let mut writer = store.chunk_writer().unwrap();
            store.publish(manifest(1, fixture.binding, vec![], b"empty")).unwrap();
            for (index, (add, choice)) in changes.into_iter().enumerate() {
                let sequence = index as u64 + 2;
                let (added, retired) = if add || model.is_empty() {
                    let pointer = writer.append(&[sequence as u8; FRAME_NONCE_BYTES], b"chunk").unwrap();
                    model.insert(pointer);
                    (vec![pointer], vec![])
                } else {
                    let pointer = *model.iter().nth(choice.index(model.len())).unwrap();
                    model.remove(&pointer);
                    (vec![], vec![pointer])
                };
                let publication = match store.chain().unwrap().next_kind() {
                    ManifestKind::Base => {
                        manifest(sequence, fixture.binding, model.iter().rev().copied().collect(), b"base")
                    }
                    ManifestKind::Delta { base } => {
                        delta(sequence, base, fixture.binding, added, retired, b"delta")
                    }
                };
                store.publish(publication).unwrap();
                let expected: Vec<_> = model.iter().copied().collect();
                prop_assert_eq!(store.chain().unwrap().chunks(), &expected);
            }
            let published = store.chain().unwrap().clone();
            drop((store, writer));
            let reopened = fixture.open();
            prop_assert_eq!(reopened.chain(), Some(&published));
            let expected: Vec<_> = model.into_iter().collect();
            prop_assert_eq!(reopened.chain().unwrap().chunks(), &expected);
        }

        /// Whatever chunks two publications name, a crash at any point of the
        /// second leaves exactly the first or exactly the second published,
        /// and every chunk the survivor names reads back as written.
        #[test]
        fn a_crash_at_any_publish_step_leaves_the_old_or_the_new_manifest(
            old_chunks in chunk_payloads(),
            new_chunks in chunk_payloads(),
            keep_old in any::<bool>(),
            crash in 0..=CRASHES.len() + 1,
            cut in any::<prop::sample::Index>(),
        ) {
            let fixture = fixture();
            let mut store = fixture.open();
            let mut written = BTreeMap::new();
            let mut writer = store.chunk_writer().unwrap();
            let mut old = Vec::new();
            for (index, sealed) in old_chunks.iter().enumerate() {
                let pointer = writer.append(&[index as u8; FRAME_NONCE_BYTES], sealed).unwrap();
                written.insert(pointer, sealed.clone());
                old.push(pointer);
            }
            let first = manifest(1, fixture.binding, old.clone(), b"first");
            store.publish(first.clone()).unwrap();

            let mut writer = store.chunk_writer().unwrap();
            let mut new = if keep_old { old.clone() } else { Vec::new() };
            for (index, sealed) in new_chunks.iter().enumerate() {
                let pointer = writer.append(&[index as u8; FRAME_NONCE_BYTES], sealed).unwrap();
                written.insert(pointer, sealed.clone());
                new.push(pointer);
            }
            let second = manifest(2, fixture.binding, new, b"second");
            let survives_new = match crash {
                step if step < CRASHES.len() => {
                    let step = CRASHES[step];
                    prop_assert!(store.publish_with(second.clone(), crash_at(step)).is_err());
                    matches!(
                        step,
                        PublishStep::Linked | PublishStep::DirectorySynced | PublishStep::Retired
                    )
                }
                step if step == CRASHES.len() => {
                    prop_assert!(store
                        .publish_with(second.clone(), crash_at(PublishStep::ChunksSynced))
                        .is_err());
                    let bytes = second.as_bytes();
                    fs::write(
                        fixture.paths.memory_ivf_manifest_staging(2),
                        &bytes[..cut.index(bytes.len())],
                    )
                    .unwrap();
                    false
                }
                _ => {
                    store.publish(second.clone()).unwrap();
                    true
                }
            };
            drop((store, writer));

            let reopened = fixture.open();
            let expected = ManifestChain::new(if survives_new { second } else { first }).unwrap();
            prop_assert_eq!(reopened.chain(), Some(&expected));
            for pointer in expected.chunks() {
                prop_assert_eq!(&sealed_of(&reopened, *pointer), &written[pointer]);
            }
        }

        /// A single damaged byte anywhere in a published chunk is caught when
        /// the chunk is read. The index still opens.
        #[test]
        fn a_chunk_with_a_corrupt_byte_is_refused_when_read(
            sealed in prop::collection::vec(any::<u8>(), 1..256),
            at in any::<prop::sample::Index>(),
            flip in 1..=u8::MAX,
        ) {
            let fixture = fixture();
            let mut store = fixture.open();
            let mut writer = store.chunk_writer().unwrap();
            let pointer = writer.append(&[5; FRAME_NONCE_BYTES], &sealed).unwrap();
            store.publish(manifest(1, fixture.binding, vec![pointer], b"p")).unwrap();
            drop((store, writer));

            let segment = fixture.paths.memory_ivf_chunk_segment(pointer.segment());
            let mut bytes = fs::read(&segment).unwrap();
            let framed = usize::try_from(pointer.framed_len()).unwrap();
            let position = usize::try_from(pointer.offset()).unwrap() + at.index(framed);
            bytes[position] ^= flip;
            fs::write(&segment, &bytes).unwrap();

            let reopened = fixture.open();
            let input = reopened.compaction_input();
            let mut buffer = Vec::new();
            let refused = input.read_chunk(pointer, &mut buffer);
            let checksum_refused = matches!(
                refused,
                Err(VectorIndexError::Chunk(ChunkError::Checksum { .. }))
            );
            prop_assert!(checksum_refused, "a damaged chunk must fail its checksum: {:?}", refused);
        }

        /// A single damaged byte anywhere in the published manifest refuses
        /// the open; a damaged manifest is never read as another one.
        #[test]
        fn a_manifest_with_a_corrupt_byte_refuses_to_open(
            payload in prop::collection::vec(any::<u8>(), 0..128),
            at in any::<prop::sample::Index>(),
            flip in 1..=u8::MAX,
        ) {
            let fixture = fixture();
            let mut store = fixture.open();
            store.publish(manifest(1, fixture.binding, Vec::new(), &payload)).unwrap();
            drop(store);

            let path = fixture.paths.memory_ivf_manifest(1);
            let mut bytes = fs::read(&path).unwrap();
            let position = at.index(bytes.len());
            bytes[position] ^= flip;
            fs::write(&path, &bytes).unwrap();
            prop_assert!(VectorIndexStore::open(fixture.paths.clone(), fixture.binding).is_err());
        }
    }
}
