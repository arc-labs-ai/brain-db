//! Batched page reads for the disk vector tier.
//!
//! A recall's disk-tier probe reads in steps: every list chunk the plan
//! probes, then every rerank row. [`PageSource::read_batch`] takes one step's
//! extents and submits them together, so a step costs one I/O round however
//! many extents it holds, and answers in request order.
//!
//! [`PageFile`] is the shard's reader. Reads are io_uring submissions on the
//! shard's glommio executor; nothing on this path waits on a blocking pool:
//!
//! - **Direct:** a `glommio::io::DmaFile` (O_DIRECT). One batch is one
//!   `DmaFile::read_many` stream, which coalesces adjacent extents and keeps
//!   up to the reactor's ring depth in flight.
//! - **Buffered:** a `glommio::io::BufferedFile`, used only where the file's
//!   filesystem refuses O_DIRECT (tmpfs, some overlay mounts). One batch is
//!   every extent's `read_at` polled together, so their submissions share a
//!   ring flush.
//!
//! The mode is chosen once, when the file is opened, by probing it: there is
//! no configuration for it.
//!
//! Every future here borrows reactor-owned buffers and is not `Send`: a
//! [`PageFile`] and its [`Page`]s belong to the executor that opened them.

use std::future::Future;
use std::io;
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::task::Poll;

use futures_lite::StreamExt;
use glommio::io::{
    BufferedFile, DmaFile, IoVec, MergedBufferLimit, ReadAmplificationLimit, ReadResult,
};
use glommio::GlommioError;

/// A byte range of a file that one read must return whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    offset: u64,
    len: NonZeroUsize,
}

impl Extent {
    /// An extent of `len` bytes at `offset`. Refused when its end is not
    /// addressable as a file offset.
    pub fn new(offset: u64, len: NonZeroUsize) -> Result<Self, PageSourceError> {
        u64::try_from(len.get())
            .ok()
            .and_then(|len| offset.checked_add(len))
            .ok_or(PageSourceError::Unaddressable {
                offset,
                len: len.get(),
            })?;
        Ok(Self { offset, len })
    }

    /// The file offset of the first byte.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The number of bytes the read returns.
    pub fn len(&self) -> NonZeroUsize {
        self.len
    }
}

/// The bytes of one extent, held in the reactor's read buffer.
#[derive(Clone, Debug)]
pub struct Page(ReadResult);

impl Deref for Page {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

/// How a [`PageFile`] reads, as its open-time probe decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadMode {
    /// O_DIRECT reads into the reactor's DMA buffers.
    Direct,
    /// Reads through the OS page cache; the filesystem refused O_DIRECT.
    Buffered,
}

#[derive(Debug, thiserror::Error)]
pub enum PageSourceError {
    #[error("extent of {len} bytes at offset {offset} ends past the addressable file range")]
    Unaddressable { offset: u64, len: usize },
    #[error("opening {path} for page reads: {source}")]
    Open { path: PathBuf, source: io::Error },
    #[error("reading a batch of {extents} extents: {source}")]
    Read { extents: usize, source: io::Error },
    #[error(
        "extent of {len} bytes at offset {offset} returned {got} bytes: it ends past the file"
    )]
    Short { offset: u64, len: usize, got: usize },
    #[error("closing a page file: {source}")]
    Close { source: io::Error },
}

/// A source of whole pages, read one batch per I/O round.
// The futures run on the shard's local executor and hold reactor buffers, so
// they are deliberately not `Send`.
#[allow(async_fn_in_trait)]
pub trait PageSource {
    /// Reads every extent. All of them are submitted before any completion is
    /// awaited; the result holds one page per extent, in request order. An
    /// extent that ends past the file refuses the batch.
    async fn read_batch(&self, extents: &[Extent]) -> Result<Vec<Page>, PageSourceError>;
}

/// A read-only file served as pages, in the mode its open-time probe chose.
#[derive(Debug)]
pub struct PageFile {
    reader: Reader,
}

#[derive(Debug)]
enum Reader {
    Direct(Rc<DmaFile>),
    Buffered(BufferedFile),
}

impl PageFile {
    /// Opens `path` for page reads, directly when its filesystem allows
    /// O_DIRECT and buffered otherwise.
    pub async fn open(path: &Path) -> Result<Self, PageSourceError> {
        let direct = DmaFile::open(path).await;
        Self::from_direct_attempt(path, direct).await
    }

    /// The read mode the probe chose.
    pub fn mode(&self) -> ReadMode {
        match self.reader {
            Reader::Direct(_) => ReadMode::Direct,
            Reader::Buffered(_) => ReadMode::Buffered,
        }
    }

    /// Closes the descriptor on the executor.
    pub async fn close(self) -> Result<(), PageSourceError> {
        let closed = match self.reader {
            Reader::Direct(file) => file.close_rc().await.map(drop),
            Reader::Buffered(file) => file.close().await,
        };
        closed.map_err(|err| PageSourceError::Close { source: err.into() })
    }

    /// Settles the read mode from an attempt to open `path` with O_DIRECT.
    ///
    /// Direct mode needs three things: the open succeeded, the descriptor
    /// carries O_DIRECT (glommio leaves it off on tmpfs), and an aligned read
    /// succeeds. A filesystem without direct I/O reports EINVAL at open or at
    /// the first read (open(2), "EINVAL ... does not support the O_DIRECT
    /// flag"); that, and only that, selects buffered reads. Any other failure
    /// is the caller's.
    async fn from_direct_attempt(
        path: &Path,
        direct: glommio::Result<DmaFile>,
    ) -> Result<Self, PageSourceError> {
        match direct {
            Ok(file) => {
                if carries_direct_flag(&file) {
                    match file.read_at_aligned(0, alignment_of(&file)).await {
                        Ok(_) => {
                            return Ok(Self {
                                reader: Reader::Direct(Rc::new(file)),
                            })
                        }
                        Err(err) if refuses_direct_io(&err) => {}
                        Err(err) => return Err(open_error(path, err)),
                    }
                }
                // The probe's verdict stands whether or not the close succeeds:
                // a failed close loses nothing this reader still needs.
                let _ = file.close().await;
            }
            Err(err) if refuses_direct_io(&err) => {}
            Err(err) => return Err(open_error(path, err)),
        }
        let file = BufferedFile::open(path)
            .await
            .map_err(|err| open_error(path, err))?;
        Ok(Self {
            reader: Reader::Buffered(file),
        })
    }
}

impl PageSource for PageFile {
    async fn read_batch(&self, extents: &[Extent]) -> Result<Vec<Page>, PageSourceError> {
        match &self.reader {
            Reader::Direct(file) => read_direct(file, extents).await,
            Reader::Buffered(file) => read_buffered(file, extents).await,
        }
    }
}

/// One extent of a direct batch, tagged with its place in the request.
struct Tagged {
    request_index: usize,
    extent: Extent,
}

impl IoVec for Tagged {
    fn pos(&self) -> u64 {
        self.extent.offset
    }

    fn size(&self) -> usize {
        self.extent.len.get()
    }
}

/// Submits the batch as one `read_many` stream. Extents go in offset order,
/// because the stream coalesces only neighbours it sees consecutively; each
/// page is put back at its request index.
///
/// Coalescing is bounded by the device's largest single request
/// (`max_sectors_kb`) and admits no read amplification beyond the O_DIRECT
/// alignment: both are device facts glommio reads from sysfs.
async fn read_direct(file: &Rc<DmaFile>, extents: &[Extent]) -> Result<Vec<Page>, PageSourceError> {
    let mut submission: Vec<Tagged> = extents
        .iter()
        .enumerate()
        .map(|(request_index, extent)| Tagged {
            request_index,
            extent: *extent,
        })
        .collect();
    submission.sort_unstable_by_key(|tagged| tagged.extent.offset);
    let mut stream = file.read_many(
        futures_lite::stream::iter(submission),
        MergedBufferLimit::DeviceMaxSingleRequest,
        ReadAmplificationLimit::NoAmplification,
    );
    let mut pages: Vec<Option<Page>> = vec![None; extents.len()];
    while let Some(read) = stream.next().await {
        let (tagged, bytes) = read.map_err(|err| PageSourceError::Read {
            extents: extents.len(),
            source: err.into(),
        })?;
        pages[tagged.request_index] = Some(whole_page(tagged.extent, bytes)?);
    }
    pages
        .into_iter()
        .zip(extents)
        .map(|(page, extent)| {
            page.ok_or(PageSourceError::Short {
                offset: extent.offset,
                len: extent.len.get(),
                got: 0,
            })
        })
        .collect()
}

/// Polls every extent's buffered read together, so all submissions are
/// queued before the executor flushes the ring and awaits completions.
async fn read_buffered(
    file: &BufferedFile,
    extents: &[Extent],
) -> Result<Vec<Page>, PageSourceError> {
    let mut reads: Vec<_> = extents
        .iter()
        .map(|extent| Box::pin(file.read_at(extent.offset, extent.len.get())))
        .collect();
    let mut done: Vec<Option<glommio::Result<ReadResult>>> = std::iter::repeat_with(|| None)
        .take(extents.len())
        .collect();
    futures_lite::future::poll_fn(|cx| {
        let mut pending = false;
        for (read, slot) in reads.iter_mut().zip(done.iter_mut()) {
            if slot.is_none() {
                match read.as_mut().poll(cx) {
                    Poll::Ready(result) => *slot = Some(result),
                    Poll::Pending => pending = true,
                }
            }
        }
        if pending {
            Poll::Pending
        } else {
            Poll::Ready(())
        }
    })
    .await;
    done.into_iter()
        .zip(extents)
        .map(|(read, extent)| {
            let read = read.ok_or(PageSourceError::Short {
                offset: extent.offset,
                len: extent.len.get(),
                got: 0,
            })?;
            let bytes = read.map_err(|err| PageSourceError::Read {
                extents: extents.len(),
                source: err.into(),
            })?;
            whole_page(*extent, bytes)
        })
        .collect()
}

/// A read that returned fewer bytes than its extent ended past the file.
fn whole_page(extent: Extent, bytes: ReadResult) -> Result<Page, PageSourceError> {
    if bytes.len() == extent.len.get() {
        Ok(Page(bytes))
    } else {
        Err(PageSourceError::Short {
            offset: extent.offset,
            len: extent.len.get(),
            got: bytes.len(),
        })
    }
}

/// Whether the open descriptor reads with O_DIRECT. glommio skips the flag on
/// tmpfs and still returns a `DmaFile`.
fn carries_direct_flag(file: &DmaFile) -> bool {
    // SAFETY: F_GETFL only reads the status flags of a descriptor this file
    // owns and keeps open for the call.
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    flags >= 0 && flags & libc::O_DIRECT != 0
}

/// One alignment unit: the smallest direct read the file admits.
fn alignment_of(file: &DmaFile) -> usize {
    usize::try_from(file.alignment()).unwrap_or(usize::MAX)
}

/// The errno a filesystem without direct I/O answers with.
fn refuses_direct_io(err: &GlommioError<()>) -> bool {
    let os_error = match err {
        GlommioError::IoError(source) | GlommioError::EnhancedIoError { source, .. } => {
            source.raw_os_error()
        }
        _ => None,
    };
    os_error == Some(libc::EINVAL)
}

fn open_error(path: &Path, err: GlommioError<()>) -> PageSourceError {
    PageSourceError::Open {
        path: path.to_path_buf(),
        source: err.into(),
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::io::Write;

    /// Runs `f` on a fresh glommio executor, as the shard runs its reads.
    fn on_executor<F, Fut, T>(f: F) -> T
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = T> + 'static,
        T: Send + 'static,
    {
        glommio::LocalExecutorBuilder::default()
            .name("page-source-test")
            .spawn(move || async move { f().await })
            .expect("spawn glommio test executor")
            .join()
            .expect("test executor returned")
    }

    /// Bytes whose value depends on their position through a full-period
    /// mixer, so a page read from the wrong offset never matches by repetition
    /// at any alignment.
    fn file_bytes(len: usize) -> Vec<u8> {
        (0..len as u64)
            .map(|i| {
                let mixed = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                (mixed >> 56) as u8 ^ (i as u8)
            })
            .collect()
    }

    fn write_file(bytes: &[u8]) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("pages");
        let mut file = std::fs::File::create(&path).expect("create");
        file.write_all(bytes).expect("write");
        file.sync_all().expect("sync");
        (dir, path)
    }

    fn extent(offset: u64, len: usize) -> Extent {
        Extent::new(offset, NonZeroUsize::new(len).expect("non-empty")).expect("addressable")
    }

    fn einval() -> glommio::Result<DmaFile> {
        Err(GlommioError::IoError(io::Error::from_raw_os_error(
            libc::EINVAL,
        )))
    }

    /// Opens `path` in each mode a host can take: the probe's own choice, and
    /// buffered as a filesystem refusing O_DIRECT forces it.
    async fn readers(path: &Path) -> Vec<PageFile> {
        let probed = PageFile::open(path).await.expect("open");
        let refused = PageFile::from_direct_attempt(path, einval())
            .await
            .expect("buffered open");
        assert_eq!(refused.mode(), ReadMode::Buffered);
        vec![probed, refused]
    }

    /// Six 4 KiB blocks and a tail off every power-of-two boundary: the file
    /// spans several units of either common logical block size (512 B and
    /// 4 KiB) and ends mid-block.
    const FILE_LEN: usize = 6 * 4096 + 777;

    #[test]
    fn a_batch_returns_every_extent_in_request_order() {
        let bytes = file_bytes(FILE_LEN);
        let (_dir, path) = write_file(&bytes);
        let modes = on_executor(move || async move {
            // Descending, overlapping, duplicated, adjacent, block-straddling
            // and tail extents, in an order that is not the file's.
            let batch = [
                extent(FILE_LEN as u64 - 5, 5),
                extent(4096 - 3, 10),
                extent(0, 1),
                extent(8192, 4096),
                extent(8192, 4096),
                extent(100, 900),
                extent(1000, 24),
                extent(12_288 + 511, 4097),
                extent(0, FILE_LEN),
            ];
            let mut modes = Vec::new();
            for reader in readers(&path).await {
                let pages = reader.read_batch(&batch).await.expect("batch");
                assert_eq!(pages.len(), batch.len());
                for (page, extent) in pages.iter().zip(&batch) {
                    let start = extent.offset() as usize;
                    assert_eq!(&page[..], &bytes[start..start + extent.len().get()]);
                }
                modes.push(reader.mode());
                reader.close().await.expect("close");
            }
            modes
        });
        eprintln!("page_source probed mode on this host: {:?}", modes[0]);
    }

    #[test]
    fn the_buffered_reader_is_chosen_when_the_filesystem_refuses_direct_io() {
        let bytes = file_bytes(FILE_LEN);
        let (_dir, path) = write_file(&bytes);
        on_executor(move || async move {
            let reader = PageFile::from_direct_attempt(&path, einval())
                .await
                .expect("buffered open");
            assert_eq!(reader.mode(), ReadMode::Buffered);
            let pages = reader
                .read_batch(&[extent(4095, 2), extent(3, 7)])
                .await
                .expect("batch");
            assert_eq!(&pages[0][..], &bytes[4095..4097]);
            assert_eq!(&pages[1][..], &bytes[3..10]);
            reader.close().await.expect("close");
        });
    }

    #[test]
    fn an_open_failure_other_than_refused_direct_io_is_reported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("missing");
        on_executor(move || async move {
            let refused = Err(GlommioError::IoError(io::Error::from_raw_os_error(
                libc::ENOENT,
            )));
            let err = PageFile::from_direct_attempt(&missing, refused)
                .await
                .expect_err("not found is not a refusal of direct I/O");
            assert!(matches!(err, PageSourceError::Open { .. }), "{err}");
            let err = PageFile::open(&missing).await.expect_err("missing file");
            assert!(matches!(err, PageSourceError::Open { .. }), "{err}");
        });
    }

    #[test]
    fn an_extent_past_the_end_of_file_refuses_the_batch() {
        let bytes = file_bytes(FILE_LEN);
        let (_dir, path) = write_file(&bytes);
        on_executor(move || async move {
            for reader in readers(&path).await {
                let err = reader
                    .read_batch(&[extent(0, 8), extent(FILE_LEN as u64 - 4, 8)])
                    .await
                    .expect_err("past the end");
                assert!(
                    matches!(err, PageSourceError::Short { len: 8, got: 4, .. }),
                    "{err}"
                );
                reader.close().await.expect("close");
            }
        });
    }

    #[test]
    fn an_extent_ending_past_the_addressable_range_is_refused() {
        let len = NonZeroUsize::new(2).expect("non-empty");
        assert!(matches!(
            Extent::new(u64::MAX, len),
            Err(PageSourceError::Unaddressable { .. })
        ));
        assert!(Extent::new(u64::MAX - 2, len).is_ok());
    }

    /// An offset at, or one byte either side of, a multiple of the smallest
    /// logical block size (512 B), or anywhere in the file.
    fn offset_strategy() -> impl Strategy<Value = u64> {
        let blocks = (FILE_LEN / 512) as u64;
        prop_oneof![
            (0..=blocks, -1i64..=1).prop_map(|(block, delta)| {
                (block * 512).saturating_add_signed(delta) % FILE_LEN as u64
            }),
            0..FILE_LEN as u64,
        ]
    }

    /// A length ending at, or one byte either side of, a 512 B boundary, or
    /// any length; clamped to the bytes left after `offset`.
    fn extent_strategy() -> impl Strategy<Value = Extent> {
        (
            offset_strategy(),
            0..=(FILE_LEN / 512),
            -1i64..=1,
            any::<bool>(),
            1..=FILE_LEN,
        )
            .prop_map(|(offset, blocks, delta, aligned_len, any_len)| {
                let left = FILE_LEN - offset as usize;
                let wanted = if aligned_len {
                    (blocks * 512).saturating_add_signed(delta as isize)
                } else {
                    any_len
                };
                extent(offset, wanted.clamp(1, left))
            })
    }

    proptest! {
        #[test]
        fn pages_read_through_either_mode_equal_the_file_bytes(
            batch in proptest::collection::vec(extent_strategy(), 1..=16)
        ) {
            let bytes = file_bytes(FILE_LEN);
            let (_dir, path) = write_file(&bytes);
            let expected: Vec<Vec<u8>> = batch
                .iter()
                .map(|e| {
                    let start = e.offset() as usize;
                    bytes[start..start + e.len().get()].to_vec()
                })
                .collect();
            let got = on_executor(move || async move {
                let mut got = Vec::new();
                for reader in readers(&path).await {
                    let pages = reader.read_batch(&batch).await.expect("batch");
                    got.push(pages.iter().map(|p| p.to_vec()).collect::<Vec<_>>());
                    reader.close().await.expect("close");
                }
                got
            });
            for pages in got {
                prop_assert_eq!(&pages, &expected);
            }
        }
    }
}
