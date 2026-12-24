//! A probe reads every segment its view named to completion. Its [`SegmentSet`]
//! keeps the descriptors open and the files in place until the set drops.
//! After the last pin drops, the shard closes the released descriptor and the
//! build seat removes the file through [`super::VectorIndexStore::retire_segment`],
//! which refuses a segment the published chain still names. Linux keeps an
//! unlinked file readable through an open descriptor, so the pin orders removal.
//!
//! The registry owns one reference to each open, unretired segment. Each set
//! owns another reference to the segments it names. Each open segment holds a
//! reference to the release queue, which the shard can retain across eviction
//! to drain releases after the registry drops. Eviction releases descriptors
//! without requesting removal of files that were still published.

use std::cell::{Cell, RefCell};
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use glommio::sync::Semaphore;

use crate::page_source::{PageFile, PageSourceError};

/// A segment pin or descriptor close failed.
#[derive(Debug, thiserror::Error)]
pub enum SegmentPinError {
    #[error("chunk segment {segment} is retired")]
    Retired { segment: u64 },
    #[error("opening chunk segment {segment}: {source}")]
    Open {
        segment: u64,
        source: PageSourceError,
    },
    #[error("closing chunk segment {segment}: {source}")]
    Close {
        segment: u64,
        source: PageSourceError,
    },
}

/// Shard-local descriptors shared by the pinned views of one vector index.
#[derive(Clone, Default)]
pub struct SegmentRegistry {
    inner: Rc<RegistryInner>,
}

#[derive(Default)]
struct RegistryInner {
    segments: RefCell<HashMap<u64, SegmentState>>,
    releases: SegmentReleaseQueue,
}

enum SegmentState {
    Opening(Rc<Semaphore>),
    Open(Rc<OpenSegment>),
    Retired,
}

impl SegmentRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pins the distinct segments named by one view, using paths from
    /// [`super::VectorIndexStore::segment_path`]. Concurrent pins share each
    /// open. An open failure leaves the segment available for another attempt.
    pub async fn pin(
        &self,
        segments: impl IntoIterator<Item = (u64, PathBuf)>,
    ) -> Result<Rc<SegmentSet>, SegmentPinError> {
        let mut files = HashMap::new();
        for (segment, path) in segments {
            if let Entry::Vacant(entry) = files.entry(segment) {
                entry.insert(self.pin_segment(segment, &path).await?);
            }
        }
        if let Some(file) = files.values().find(|file| file.is_retired()) {
            return Err(SegmentPinError::Retired {
                segment: file.segment,
            });
        }
        Ok(Rc::new(SegmentSet { files }))
    }

    async fn pin_segment(
        &self,
        segment: u64,
        path: &Path,
    ) -> Result<Rc<OpenSegment>, SegmentPinError> {
        let _opening = loop {
            let wait = match self.inner.segments.borrow_mut().entry(segment) {
                Entry::Occupied(entry) => match entry.get() {
                    SegmentState::Opening(wait) => Rc::clone(wait),
                    SegmentState::Open(file) => return Ok(Rc::clone(file)),
                    SegmentState::Retired => return Err(SegmentPinError::Retired { segment }),
                },
                Entry::Vacant(entry) => {
                    // Waiters resume only when the in-flight open settles.
                    let finished = Rc::new(Semaphore::new(0));
                    entry.insert(SegmentState::Opening(Rc::clone(&finished)));
                    break Opening {
                        registry: &self.inner,
                        segment,
                        finished,
                    };
                }
            };
            let _ = wait.acquire(1).await;
        };

        let file = PageFile::open(path)
            .await
            .map_err(|source| SegmentPinError::Open { segment, source })?;
        let mut segments = self.inner.segments.borrow_mut();
        let state = segments
            .get_mut(&segment)
            .expect("the open owns its registry entry");
        let retired = matches!(state, SegmentState::Retired);
        let file = Rc::new(OpenSegment::new(
            segment,
            file,
            retired,
            self.release_queue(),
        ));
        if retired {
            return Err(SegmentPinError::Retired { segment });
        }
        *state = SegmentState::Open(Rc::clone(&file));
        Ok(file)
    }

    /// Stops sharing a segment the published view no longer names. Its
    /// descriptor is released when the last pin drops, or immediately if no
    /// pin holds it. Unknown and already retired segments have no effect.
    pub fn retire(&self, segment: u64) {
        let mut segments = self.inner.segments.borrow_mut();
        if let Some(state) = segments.get_mut(&segment) {
            if let SegmentState::Open(file) = std::mem::replace(state, SegmentState::Retired) {
                file.retire();
            }
        }
    }

    /// Retains access to descriptor releases after the registry is evicted.
    pub fn release_queue(&self) -> SegmentReleaseQueue {
        self.inner.releases.clone()
    }

    /// Takes all released descriptors in release order.
    pub fn take_released(&self) -> Vec<ReleasedSegment> {
        self.inner.releases.take_released()
    }

    /// Counts the open descriptors held by the registry, pins and release
    /// queue. Draining the queue transfers those descriptors to the caller.
    pub fn open_segments(&self) -> usize {
        self.inner.releases.held()
    }
}

/// Owns an in-flight open and wakes waiters after the entry becomes open,
/// is retired, or is cleared on error or cancellation.
struct Opening<'a> {
    registry: &'a RegistryInner,
    segment: u64,
    finished: Rc<Semaphore>,
}

impl Drop for Opening<'_> {
    fn drop(&mut self) {
        let mut segments = self.registry.segments.borrow_mut();
        if let Entry::Occupied(entry) = segments.entry(self.segment) {
            if matches!(entry.get(), SegmentState::Opening(_)) {
                entry.remove();
            }
        }
        drop(segments);
        self.finished.close();
    }
}

/// The segment descriptors pinned by one published view.
#[derive(Debug)]
pub struct SegmentSet {
    files: HashMap<u64, Rc<OpenSegment>>,
}

impl SegmentSet {
    pub fn file(&self, segment: u64) -> Option<&PageFile> {
        self.files.get(&segment).map(|file| file.file())
    }

    pub fn segments(&self) -> impl Iterator<Item = u64> + '_ {
        self.files.keys().copied()
    }
}

#[derive(Debug)]
struct OpenSegment {
    segment: u64,
    file: Option<PageFile>,
    retired: Cell<bool>,
    releases: SegmentReleaseQueue,
}

impl OpenSegment {
    fn new(segment: u64, file: PageFile, retired: bool, releases: SegmentReleaseQueue) -> Self {
        releases.track_open();
        Self {
            segment,
            file: Some(file),
            retired: Cell::new(retired),
            releases,
        }
    }

    fn file(&self) -> &PageFile {
        self.file.as_ref().expect("only drop takes the descriptor")
    }

    fn retire(&self) {
        self.retired.set(true);
    }

    fn is_retired(&self) -> bool {
        self.retired.get()
    }
}

impl Drop for OpenSegment {
    fn drop(&mut self) {
        self.releases.release(ReleasedSegment {
            segment: self.segment,
            file: self.file.take().expect("only drop takes the descriptor"),
            retire: self.is_retired(),
        });
    }
}

/// The shard-local queue of descriptors awaiting close, including after
/// eviction. It owns released descriptors until a caller drains it.
#[derive(Clone, Debug, Default)]
pub struct SegmentReleaseQueue {
    inner: Rc<ReleaseQueueInner>,
}

#[derive(Debug, Default)]
struct ReleaseQueueInner {
    held: Cell<usize>,
    released: RefCell<Vec<ReleasedSegment>>,
}

impl SegmentReleaseQueue {
    /// Takes all released descriptors in release order.
    pub fn take_released(&self) -> Vec<ReleasedSegment> {
        let released = std::mem::take(&mut *self.inner.released.borrow_mut());
        self.inner.held.set(self.inner.held.get() - released.len());
        released
    }

    fn held(&self) -> usize {
        self.inner.held.get()
    }

    fn track_open(&self) {
        self.inner.held.set(self.held() + 1);
    }

    fn release(&self, segment: ReleasedSegment) {
        self.inner.released.borrow_mut().push(segment);
    }
}

/// A descriptor whose last registry or view reference has dropped.
#[derive(Debug)]
pub struct ReleasedSegment {
    segment: u64,
    file: PageFile,
    retire: bool,
}

impl ReleasedSegment {
    /// Closes the descriptor on the executor. A returned segment is ready
    /// for removal by the build seat. Eviction alone requests no removal.
    pub async fn close(self) -> Result<Option<u64>, SegmentPinError> {
        self.file
            .close()
            .await
            .map_err(|source| SegmentPinError::Close {
                segment: self.segment,
                source,
            })?;
        Ok(self.retire.then_some(self.segment))
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use std::future::Future;

    use crate::frames::FRAME_NONCE_BYTES;
    use crate::layout::SpacePaths;
    use crate::namespace_catalog::NamespaceUuid;
    use crate::page_source::PageSource;
    use crate::vector_index::{ChunkPointer, IndexBinding, ManifestDraft, VectorIndexStore};
    use crate::{GenerationFileIdentity, SpaceIdentity};

    use super::*;

    fn with_executor<F, Fut>(test: F)
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = ()> + 'static,
    {
        glommio::LocalExecutorBuilder::default()
            .name("segment-pins-test")
            .spawn(test)
            .unwrap()
            .join()
            .unwrap();
    }

    fn publish_base(
        store: &mut VectorIndexStore,
        sequence: u64,
        payloads: &[&[u8]],
    ) -> Vec<ChunkPointer> {
        let mut writer = store.chunk_writer().unwrap();
        let pointers: Vec<_> = payloads
            .iter()
            .map(|payload| writer.append(&[0; FRAME_NONCE_BYTES], payload).unwrap())
            .collect();
        let manifest = ManifestDraft::base(sequence, *store.binding(), pointers.clone())
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], b"manifest")
            .unwrap();
        store.publish(manifest).unwrap();
        pointers
    }

    #[test]
    fn a_segment_retired_during_a_probe_is_read_to_completion() {
        let dir = tempfile::tempdir().unwrap();
        let space = brain_core::SpaceId(uuid::Uuid::new_v4());
        let paths = SpacePaths::at(dir.path(), space);
        paths.ensure_dirs().unwrap();
        let identity =
            SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::new_v4()).unwrap();
        let binding = IndexBinding::new(identity, GenerationFileIdentity::mint(), [0; 16]);
        let mut store = VectorIndexStore::open(paths, binding).unwrap();
        let payloads: &[&[u8]] = &[b"first chunk", b"second chunk", b"last chunk"];
        let pointers = publish_base(&mut store, 1, payloads);
        assert!(pointers.iter().all(|pointer| pointer.segment() == 0));
        let path = store.segment_path(0).unwrap();

        with_executor(move || async move {
            let registry = SegmentRegistry::new();
            let pinned = registry.pin([(0, path.clone())]).await.unwrap();

            let compacted = publish_base(&mut store, 2, &[b"compacted chunk"]);
            assert_eq!(compacted[0].segment(), 1);
            assert_eq!(store.chain().unwrap().chunks(), compacted);
            let current = registry
                .pin([(1, store.segment_path(1).unwrap())])
                .await
                .unwrap();
            registry.retire(0);
            assert!(registry.take_released().is_empty());
            assert_eq!(registry.open_segments(), 2);

            let extents: Vec<_> = pointers
                .iter()
                .map(|pointer| pointer.extent().unwrap())
                .collect();
            let pages = pinned.file(0).unwrap().read_batch(&extents).await.unwrap();
            assert_eq!(pages.len(), pointers.len());
            for ((pointer, expected), page) in pointers.iter().zip(payloads).zip(&pages) {
                assert_eq!(pointer.accept(page).unwrap().sealed(), *expected);
            }
            drop(pages);
            assert!(path.exists());
            drop(pinned);
            assert_eq!(registry.open_segments(), 2);
            let [released]: [ReleasedSegment; 1] = registry.take_released().try_into().unwrap();
            assert_eq!(registry.open_segments(), 1);
            assert_eq!(released.close().await.unwrap(), Some(0));
            assert!(path.exists());
            assert!(store.retire_segment(0).unwrap());
            assert!(!path.exists());

            let releases = registry.release_queue();
            drop(current);
            drop(registry);
            let [released]: [ReleasedSegment; 1] = releases.take_released().try_into().unwrap();
            assert_eq!(released.close().await.unwrap(), None);
        });
    }

    #[test]
    fn a_retired_segment_nobody_pins_is_released_at_once() {
        with_executor(|| async {
            let first = tempfile::NamedTempFile::new().unwrap();
            let second = tempfile::NamedTempFile::new().unwrap();
            let registry = SegmentRegistry::new();
            let pinned = registry
                .pin([
                    (0, first.path().to_path_buf()),
                    (1, second.path().to_path_buf()),
                ])
                .await
                .unwrap();
            drop(pinned);
            assert!(registry.take_released().is_empty());

            registry.retire(1);
            registry.retire(0);
            registry.retire(1);
            let [first_release, second_release]: [ReleasedSegment; 2] =
                registry.take_released().try_into().unwrap();
            assert_eq!(registry.open_segments(), 0);
            assert_eq!(first_release.close().await.unwrap(), Some(1));
            assert_eq!(second_release.close().await.unwrap(), Some(0));
            assert!(registry.take_released().is_empty());
        });
    }

    #[test]
    fn pinning_a_segment_twice_opens_it_once() {
        with_executor(|| async {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("segment");
            let registry = SegmentRegistry::new();
            assert!(matches!(
                registry.pin([(0, path.clone())]).await,
                Err(SegmentPinError::Open { segment: 0, .. })
            ));
            assert_eq!(registry.open_segments(), 0);
            std::fs::write(&path, b"chunk").unwrap();

            let clone = registry.clone();
            let (first, second) = futures_lite::future::zip(
                registry.pin([(0, path.clone()), (0, path.clone())]),
                clone.pin([(0, path)]),
            )
            .await;
            let first = first.unwrap();
            let second = second.unwrap();
            assert!(first.segments().eq([0]));
            assert!(std::ptr::eq(
                first.file(0).unwrap(),
                second.file(0).unwrap()
            ));
            assert_eq!(registry.open_segments(), 1);

            registry.retire(0);
            drop(first);
            assert!(registry.take_released().is_empty());
            drop(second);
            let [released]: [ReleasedSegment; 1] = clone.take_released().try_into().unwrap();
            assert_eq!(released.close().await.unwrap(), Some(0));
        });
    }

    #[test]
    fn a_retired_segment_cannot_be_pinned_again() {
        with_executor(|| async {
            let file = tempfile::NamedTempFile::new().unwrap();
            let path = file.path().to_owned();
            let registry = SegmentRegistry::new();
            registry.retire(0);
            let pinned = registry.pin([(0, path.clone())]).await.unwrap();
            registry.retire(0);
            assert!(matches!(
                registry.pin([(0, path.clone())]).await,
                Err(SegmentPinError::Retired { segment: 0 })
            ));
            drop(pinned);
            let [released]: [ReleasedSegment; 1] = registry.take_released().try_into().unwrap();
            assert_eq!(released.close().await.unwrap(), Some(0));
            assert!(matches!(
                registry.pin([(0, path)]).await,
                Err(SegmentPinError::Retired { segment: 0 })
            ));
        });
    }

    #[test]
    fn a_registry_dropped_under_a_live_view_releases_without_retiring() {
        with_executor(|| async {
            let file = tempfile::NamedTempFile::new().unwrap();
            let registry = SegmentRegistry::new();
            let pinned = registry.pin([(0, file.path().to_owned())]).await.unwrap();
            let releases = registry.release_queue();
            drop(registry);
            assert!(pinned.file(0).is_some());
            assert!(releases.take_released().is_empty());
            drop(pinned);
            let [released]: [ReleasedSegment; 1] = releases.take_released().try_into().unwrap();
            assert_eq!(released.close().await.unwrap(), None);
            assert!(file.path().exists());
        });
    }
}
