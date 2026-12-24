//! Point-in-time file images by copy-before-overwrite.
//!
//! The writer preserves a block before changing its first byte. The copier
//! holds the same lock for one block at a time. A failed image is discarded
//! without rejecting writes to the live file.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::sync::Arc;

use parking_lot::{Mutex, MutexGuard};

/// Serializes the capture boundary and the writes of one source file.
#[derive(Debug, Default)]
pub struct CaptureCell {
    active: Mutex<Option<BlockImage>>,
}

impl CaptureCell {
    /// Preserve the affected range and perform a write under one lock.
    pub fn write<T>(&self, range: Range<u64>, write: impl FnOnce() -> T) -> T {
        let mut active = self.active.lock();
        if let Some(image) = active.as_mut() {
            image.preserve(range);
        }
        write()
    }

    /// Start an image under the writer lock. The caller owns the empty target.
    /// A successful clone already contains the entire image.
    pub fn begin(
        self: &Arc<Self>,
        source: File,
        target: File,
        clone: impl FnOnce(&File, &File) -> bool,
    ) -> io::Result<ImageCapture> {
        let mut active = self.active.lock();
        if active.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "file capture is active",
            ));
        }
        if clone(&source, &target) {
            return Ok(ImageCapture(Capture::Cloned(target)));
        }
        *active = Some(BlockImage::new(source, target)?);
        Ok(ImageCapture(Capture::Copying(CaptureLease(Some(
            self.clone(),
        )))))
    }
}

/// Owns the image until completion or cancellation.
pub struct ImageCapture(Capture);

enum Capture {
    Cloned(File),
    Copying(CaptureLease),
}

impl ImageCapture {
    /// Copy the remaining blocks and sync the finished image.
    pub fn finish(self) -> io::Result<()> {
        self.finish_with(|| {})
    }

    /// Notify the caller between copy steps, outside the writer lock.
    pub fn finish_with(self, mut between_chunks: impl FnMut()) -> io::Result<()> {
        match self.0 {
            Capture::Cloned(target) => target.sync_all(),
            Capture::Copying(mut lease) => {
                loop {
                    let mut active = lease.cell().active.lock();
                    let image = active.as_mut().expect("capture lease owns the image");
                    if image.failure.is_some()
                        || image.next_chunk == image.len_at_start.div_ceil(image.chunk_size())
                    {
                        break;
                    }
                    image.copy_next()?;
                    MutexGuard::unlock_fair(active);
                    between_chunks();
                }
                let image = lease.take_image();
                if let Some(error) = image.failure {
                    return Err(error);
                }
                image.target.set_len(image.len_at_start)?;
                image.target.sync_all()
            }
        }
    }
}

struct CaptureLease(Option<Arc<CaptureCell>>);

impl CaptureLease {
    fn cell(&self) -> &CaptureCell {
        self.0.as_deref().expect("capture lease is active")
    }

    fn take_image(&mut self) -> BlockImage {
        let cell = self.0.take().expect("capture lease is active");
        let mut active = cell.active.lock();
        active.take().expect("capture lease owns the image")
    }
}

impl Drop for CaptureLease {
    fn drop(&mut self) {
        if self.0.is_some() {
            drop(self.take_image());
        }
    }
}

#[derive(Debug)]
struct BlockImage {
    source: File,
    target: File,
    len_at_start: u64,
    scratch: Vec<u8>,
    next_chunk: u64,
    preserved: BTreeMap<u64, u64>,
    failure: Option<io::Error>,
}

impl BlockImage {
    fn new(source: File, target: File) -> io::Result<Self> {
        let metadata = source.metadata()?;
        // st_blksize is the filesystem's reported optimal I/O size.
        let chunk_size = usize::try_from(metadata.blksize())
            .ok()
            .filter(|size| *size != 0)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid I/O block size"))?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(chunk_size)
            .map_err(io::Error::other)?;
        scratch.resize(chunk_size, 0);
        Ok(Self {
            source,
            target,
            len_at_start: metadata.len(),
            scratch,
            next_chunk: 0,
            preserved: BTreeMap::new(),
            failure: None,
        })
    }

    fn chunk_size(&self) -> u64 {
        self.scratch.len() as u64
    }

    fn preserve(&mut self, range: Range<u64>) {
        let end = range.end.min(self.len_at_start);
        if self.failure.is_some() || range.start >= end {
            return;
        }
        let chunk_size = self.chunk_size();
        let first = (range.start / chunk_size).max(self.next_chunk);
        for chunk in first..end.div_ceil(chunk_size) {
            let (word, mask) = Self::bit(chunk);
            if self
                .preserved
                .get(&word)
                .is_some_and(|bits| bits & mask != 0)
            {
                continue;
            }
            if let Err(error) = self.copy_chunk(chunk) {
                self.failure = Some(error);
                break;
            }
            *self.preserved.entry(word).or_default() |= mask;
        }
    }

    fn copy_next(&mut self) -> io::Result<()> {
        let chunk = self.next_chunk;
        let (word, mask) = Self::bit(chunk);
        match self.preserved.get_mut(&word) {
            Some(bits) if *bits & mask != 0 => {
                *bits &= !mask;
                if *bits == 0 {
                    self.preserved.remove(&word);
                }
            }
            _ => self.copy_chunk(chunk)?,
        }
        self.next_chunk += 1;
        Ok(())
    }

    fn bit(chunk: u64) -> (u64, u64) {
        let bits_per_word = u64::from(u64::BITS);
        (chunk / bits_per_word, 1 << (chunk % bits_per_word))
    }

    fn copy_chunk(&mut self, chunk: u64) -> io::Result<()> {
        let offset = chunk * self.chunk_size();
        let len = (self.len_at_start - offset).min(self.chunk_size()) as usize;
        let bytes = &mut self.scratch[..len];
        self.source.read_exact_at(bytes, offset)?;
        self.target.write_all_at(bytes, offset)?;
        Ok(())
    }
}
