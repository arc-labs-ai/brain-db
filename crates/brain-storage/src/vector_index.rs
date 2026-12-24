//! A generation's on-disk vector index: sealed code chunks in append-only
//! segments, and one manifest that publishes them.
//!
//! ## What the store guarantees
//!
//! **A publication is atomic.** A manifest is written to a staging name,
//! synced, linked to its published name (a link never replaces an existing
//! name), and the directory is synced. A crash at any point leaves either the
//! previous manifest or the new one as the newest published manifest, never a
//! mix, and the staging file is removed at the next open.
//!
//! **A chunk is durable before anything names it.** Publishing syncs every
//! chunk segment the manifest names before the manifest is written.
//!
//! **Only published bytes are read.** Opening validates the newest manifest's
//! checksum and binding, checks that each pointer's extent ends inside its
//! segment, cuts every segment back to its last published chunk, and removes
//! unnamed segments. Opening reads segment headers and leaves chunk bytes
//! unread. Each chunk read is checked against the CRC32C its pointer carries.
//! Opening is idempotent: a second open finds nothing to repair.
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

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::layout::{memory_ivf_chunk_sequence, memory_ivf_entry, MemoryIvfEntry, SpacePaths};

pub use chunks::{
    ChunkError, ChunkPointer, ChunkSegmentWriter, SealedChunk, CHUNK_FRAMING_BYTES,
    CHUNK_POINTER_BYTES,
};
pub use manifest::{
    BindingField, IndexBinding, Manifest, ManifestDraft, ManifestError, MANIFEST_MAGIC,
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
    #[error("manifest named {named} carries sequence {found}")]
    ManifestSequence { named: u64, found: u64 },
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
    #[error("manifest {sequence} is already published")]
    Conflict { sequence: u64 },
    #[error("chunk segment sequences are exhausted")]
    SequenceExhausted,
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

/// One generation's on-disk vector index, opened and validated.
#[derive(Debug)]
pub struct VectorIndexStore {
    paths: SpacePaths,
    binding: IndexBinding,
    manifest: Option<Manifest>,
    segments: HashMap<u64, File>,
    next_segment: u64,
}

impl VectorIndexStore {
    /// Open the index under `paths` for `binding`, repairing what a crash left.
    ///
    /// Creates the index directories when absent. Staging manifests, manifests
    /// older than the newest, segments the newest manifest does not name and
    /// segment bytes past its last chunk are removed, and every change is
    /// synced before success. An index with no manifest opens empty.
    ///
    /// # Errors
    /// A newest manifest that is damaged or bound elsewhere, a pointer whose
    /// extent ends past its segment, a missing or foreign segment, or a name
    /// the index never writes. The caller then discards the index and rebuilds
    /// it.
    pub fn open(paths: SpacePaths, binding: IndexBinding) -> Result<Self, VectorIndexError> {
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
        let newest = manifests.iter().copied().max();
        let manifest = newest
            .map(|sequence| read_manifest(&paths, sequence, &binding))
            .transpose()?;
        for sequence in manifests
            .into_iter()
            .filter(|sequence| Some(*sequence) != newest)
        {
            remove_if_present(&paths.memory_ivf_manifest(sequence))?;
        }

        let published = manifest.as_ref().map(by_segment).unwrap_or_default();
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
                chunks::truncate_to(&file, end)?;
                segments.insert(sequence, file);
            } else {
                remove_if_present(&entry.path())?;
            }
        }
        if let Some(segment) = published
            .keys()
            .find(|segment| !segments.contains_key(segment))
        {
            return Err(VectorIndexError::MissingSegment { segment: *segment });
        }
        sync_directory(&paths.memory_ivf_chunks())?;
        sync_directory(&paths.memory_ivf())?;
        Ok(Self {
            paths,
            binding,
            manifest,
            segments,
            next_segment,
        })
    }

    /// Remove an index whole, so the next open starts empty.
    ///
    /// An absent index is not an error. The parent directory is synced.
    pub fn discard(paths: &SpacePaths) -> io::Result<()> {
        match fs::remove_dir_all(paths.memory_ivf()) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        }
        sync_directory(&paths.derived())
    }

    /// The published manifest, or `None` for an index never published.
    #[must_use]
    pub const fn manifest(&self) -> Option<&Manifest> {
        self.manifest.as_ref()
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

    /// Publish `manifest` atomically, replacing the published one.
    ///
    /// Every named segment's header and published length are checked and the
    /// segment is synced first. On success the new manifest is the only one
    /// published.
    ///
    /// # Errors
    /// A manifest bound elsewhere, one whose sequence does not follow the
    /// published one, a pointer whose extent ends past its segment, or an I/O
    /// failure. After a failure the published manifest is the previous one or
    /// the new one; the next [`Self::open`] says which.
    pub fn publish(&mut self, manifest: Manifest) -> Result<(), VectorIndexError> {
        self.publish_with(manifest, |_| Ok(()))
    }

    fn publish_with(
        &mut self,
        manifest: Manifest,
        mut reached: impl FnMut(PublishStep) -> io::Result<()>,
    ) -> Result<(), VectorIndexError> {
        if !manifest.is_bound_to(&self.binding) {
            return Err(VectorIndexError::ForeignManifest);
        }
        let sequence = manifest.sequence();
        if let Some(published) = &self.manifest {
            if sequence <= published.sequence() {
                return Err(VectorIndexError::StaleSequence {
                    published: published.sequence(),
                    offered: sequence,
                });
            }
        }
        let space = self.binding.identity().space();
        let mut segments = HashMap::new();
        for (segment, pointers) in by_segment(&manifest) {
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
        if let Some(previous) = &self.manifest {
            remove_if_present(&self.paths.memory_ivf_manifest(previous.sequence()))?;
        }
        sync_directory(&self.paths.memory_ivf())?;
        reached(PublishStep::Retired)?;
        self.manifest = Some(manifest);
        self.segments = segments;
        Ok(())
    }

    /// The path of a segment named by the published manifest, for the shard
    /// reader to open as a [`PageFile`](crate::page_source::PageFile).
    ///
    /// Recall reads chunks only through [`ChunkPointer::extent`], a page
    /// source and [`ChunkPointer::accept`].
    ///
    /// # Errors
    /// [`VectorIndexError::UnpublishedSegment`] if the manifest does not name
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

    /// Remove a chunk segment the published manifest no longer names.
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
        let segment = pointer.segment();
        let file = self
            .store
            .segments
            .get(&segment)
            .ok_or(VectorIndexError::UnpublishedSegment { segment })?;
        Ok(chunks::read_chunk(file, pointer, buffer)?)
    }
}

/// A manifest's pointers grouped by segment.
fn by_segment(manifest: &Manifest) -> HashMap<u64, Vec<ChunkPointer>> {
    let mut groups: HashMap<u64, Vec<ChunkPointer>> = HashMap::new();
    for pointer in manifest.chunks() {
        groups.entry(pointer.segment()).or_default().push(*pointer);
    }
    groups
}

fn read_manifest(
    paths: &SpacePaths,
    sequence: u64,
    binding: &IndexBinding,
) -> Result<Manifest, VectorIndexError> {
    let bytes = fs::read(paths.memory_ivf_manifest(sequence))?;
    let manifest = Manifest::decode(bytes, binding)
        .map_err(|source| VectorIndexError::Manifest { sequence, source })?;
    if manifest.sequence() != sequence {
        return Err(VectorIndexError::ManifestSequence {
            named: sequence,
            found: manifest.sequence(),
        });
    }
    Ok(manifest)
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
    use std::collections::BTreeMap;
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
        ManifestDraft::new(sequence, binding, chunks)
            .unwrap()
            .finish(&[sequence as u8; FRAME_NONCE_BYTES], payload)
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
        assert_eq!(reopened.manifest(), Some(&first));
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
        assert_eq!(reopened.manifest().unwrap().chunks(), &[published]);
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
        assert!(fixture.open().manifest().is_some());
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
        assert!(empty.manifest().is_none());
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
        assert_eq!(fixture.open().manifest(), Some(&first));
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
            .publish(manifest(2, fixture.binding, vec![new_chunk], b"p"))
            .unwrap();
        assert!(store.retire_segment(old.sequence()).unwrap());
        assert!(!fixture
            .paths
            .memory_ivf_chunk_segment(old.sequence())
            .exists());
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
            let expected = if survives_new { &second } else { &first };
            prop_assert_eq!(reopened.manifest(), Some(expected));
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
