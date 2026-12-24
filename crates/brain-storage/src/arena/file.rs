//! The arena file: open, mmap, read/write slots, grow.
//!
//! `ArenaFile` owns one `arena.bin` and the mmap'd view of it. The file
//! has a 4096-byte header followed by a contiguous array of fixed-size
//! `Slot` (64 bytes each).
//!
//! ## Why hand-rolled libc instead of `memmap2`
//!
//! Growth uses `mremap(2)` with `MREMAP_MAYMOVE`. `memmap2` does not
//! expose `mremap`, so going through it would force the *fallback* path
//! (unmap-then-mmap). Hand-rolling lets us use the primary path and keeps
//! a single owned region we grow in place. Every `unsafe` block in this
//! file carries a `// SAFETY:` comment and is the smallest scope that
//! compiles.
//!
//! ## Concurrency
//!
//! At this layer:
//! - `slot(&self, idx) -> &Slot` allows multiple concurrent reads of
//!   different slots through `&Arc<ArenaFile>`.
//! - `slot_mut(&mut self, idx) -> &mut Slot` and `grow_to(&mut self, ...)`
//!   require exclusive access.
//!
//! The single-writer-per-shard discipline is a higher-level concern: the
//! shard holds its `ArenaFile` in an `Rc<RefCell<…>>` on one Glommio
//! executor, so there is no cross-thread access and the `RefCell` catches
//! any overlapping borrow at runtime.
//!
//! ## Capture
//!
//! A capture borrows the arena at a mutation boundary and preserves a block
//! before its first overwrite. File reads see the original mapped bytes
//! through the unified page cache. The image retains the length and header
//! at that boundary, while the live mapping can continue to grow and change.
//! Flushing the mapping makes bytes durable while leaving them writable, so
//! a flush alone cannot provide a point-in-time image. Copy-before-overwrite
//! gives that image while the copier releases the writer lock between blocks.
//! A reactor mutation preserves at most one st_blksize read and write per
//! touched block per capture, bounded by the captured extent.

use core::ptr::NonNull;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::Arc;

use crate::arena::slot::{Slot, SLOT_SIZE, VECTOR_DIM};
use crate::block_image::{CaptureCell, ImageCapture};

// ---------------------------------------------------------------------------
// Header.
// ---------------------------------------------------------------------------

/// Header size in bytes.
pub const HEADER_LEN: usize = 4096;

/// Magic bytes at offset 0 of the header.
pub const HEADER_MAGIC: [u8; 4] = *b"BARN";

/// End of the CRC-covered region within the header.
pub const HEADER_CRC_COVERAGE_END: usize = core::mem::offset_of!(HeaderRaw, header_crc32c);

/// Default initial capacity for a fresh arena.
pub const DEFAULT_INITIAL_CAPACITY_SLOTS: u64 = 1024;

/// The header's `embedding_model_fp_active` value meaning "no
/// embedding model bound". A real fingerprint is a truncated BLAKE3
/// and takes this value with probability 2⁻¹²⁸, so an embedder
/// reporting it is a test double and binds nothing.
pub const NO_MODEL_BOUND: [u8; 16] = [0; 16];

/// Test-only counter: every call to `ArenaFile::msync_all` bumps this.
/// The checkpoint test reads it to verify the syscall fires between
/// `CHECKPOINT_BEGIN` and `CHECKPOINT_END`.
#[cfg(test)]
pub static MSYNC_ALL_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Header struct mirroring byte-for-byte. `#[repr(C)]`,
/// no implicit padding.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeaderRaw {
    magic: [u8; 4],
    shard_uuid: [u8; 16],
    // Embedding dimension assertion, independent of metadata-only slot size.
    vector_dim: u32,
    slot_count_capacity: u64,
    slot_count_in_use: u64,
    embedding_model_fp_active: [u8; 16],
    created_at_unix_nanos: u64,
    last_grow_at_unix_nanos: u64,
    slot_size: u32,
    header_crc32c: u32,
    reserved: [u8; 4016],
}

// SAFETY: HeaderRaw is `#[repr(C)]`, contains only Pod fields (integers and
// byte arrays), and has no implicit padding (size = 4096, verified by the
// const block below). All bit patterns of every field are valid values.
unsafe impl bytemuck::Zeroable for HeaderRaw {}
unsafe impl bytemuck::Pod for HeaderRaw {}

// Compile-time invariants for the header layout.
const _: () = {
    use core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<HeaderRaw>() == HEADER_LEN);
    assert!(align_of::<HeaderRaw>() == 8);
    assert!(VECTOR_DIM <= u32::MAX as usize);
    assert!(SLOT_SIZE <= u32::MAX as usize);
    assert!(offset_of!(HeaderRaw, magic) == 0);
    assert!(offset_of!(HeaderRaw, shard_uuid) == 4);
    assert!(offset_of!(HeaderRaw, vector_dim) == 20);
    assert!(offset_of!(HeaderRaw, slot_count_capacity) == 24);
    assert!(offset_of!(HeaderRaw, slot_count_in_use) == 32);
    assert!(offset_of!(HeaderRaw, embedding_model_fp_active) == 40);
    assert!(offset_of!(HeaderRaw, created_at_unix_nanos) == 56);
    assert!(offset_of!(HeaderRaw, last_grow_at_unix_nanos) == 64);
    assert!(offset_of!(HeaderRaw, slot_size) == 72);
    assert!(offset_of!(HeaderRaw, header_crc32c) == 76);
    assert!(offset_of!(HeaderRaw, reserved) == 80);
};

fn unix_nanos_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(thiserror::Error, Debug)]
pub enum ArenaOpenError {
    #[error("arena io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("initial_capacity_slots must be ≥ 1")]
    InitialCapacityZero,

    #[error("file is too small to contain a 4096-byte header (size = {size})")]
    FileTooSmall { size: u64 },

    #[error("invalid magic: expected b\"BARN\", got {0:?}")]
    InvalidMagic([u8; 4]),

    #[error(
        "embedding dimension mismatch: arena header declares {found}, build expects {expected}"
    )]
    BadVectorDim { expected: u32, found: u32 },

    #[error("slot_size mismatch: expected {expected}, header says {found}")]
    BadSlotSize { expected: u32, found: u32 },

    #[error("header CRC mismatch: expected {expected:#010x}, computed {actual:#010x}")]
    HeaderCrcMismatch { expected: u32, actual: u32 },

    #[error("shard_uuid mismatch: expected {expected:?}, header says {found:?}")]
    ShardUuidMismatch { expected: [u8; 16], found: [u8; 16] },

    #[error(
        "header.slot_count_capacity ({capacity_slots}) is inconsistent with file size \
         ({file_size}); the file must hold the header followed by exactly \
         capacity_slots fixed-size slots"
    )]
    FileSizeInconsistent { capacity_slots: u64, file_size: u64 },

    #[error("mmap failed: {0}")]
    MmapFailed(std::io::Error),

    #[error("fallocate failed during create: {0}")]
    FallocateFailed(std::io::Error),
}

/// Failure from [`ArenaFile::bind_embedding_model`].
#[derive(thiserror::Error, Debug)]
pub enum ArenaBindError {
    /// The binding did not reach stable storage, so the arena still
    /// holds no model and the next open re-offers one.
    #[error("msync failed while binding the embedding model: {0}")]
    MsyncFailed(std::io::Error),
}

#[derive(thiserror::Error, Debug)]
pub enum ArenaGrowError {
    #[error("arena cannot shrink (current = {current}, requested = {requested})")]
    ShrinkRequested { current: u64, requested: u64 },

    #[error("fallocate failed: {0}")]
    FallocateFailed(std::io::Error),

    #[error("mremap failed: {0}")]
    MremapFailed(std::io::Error),

    #[error("msync failed: {0}")]
    MsyncFailed(std::io::Error),
}

// ---------------------------------------------------------------------------
// ArenaFile.
// ---------------------------------------------------------------------------

/// Owns one shard's `arena.bin` and the mmap'd view of it.
pub struct ArenaFile {
    file: Arc<File>,
    capture: Arc<CaptureCell>,
    base: NonNull<u8>,
    file_size: usize,
    capacity_slots: u64,
    shard_uuid: [u8; 16],
}

// SAFETY: `ArenaFile` exclusively owns its mmap region (no aliased pointers
// leak; we hand out only `&Slot`/`&mut Slot` references whose lifetimes are
// bound to `&self` / `&mut self`). The kernel guarantees the mapping is
// stable across thread boundaries; nothing in `ArenaFile` is thread-local.
unsafe impl Send for ArenaFile {}
// SAFETY: read-only access through `&self` (i.e. `slot()`) returns `&Slot`,
// which is safe to share. Mutations require `&mut self`, which the borrow
// checker prevents from coexisting with `&self`. Any concurrent-writer
// discipline lives one layer up.
unsafe impl Sync for ArenaFile {}

impl ArenaFile {
    /// Open an existing arena at `path`, or create a new one if absent.
    ///
    /// On open: the header is validated. `shard_uuid` must match the
    /// stored one; mismatch → `ShardUuidMismatch`.
    ///
    /// On create: the file is `fallocate`'d to `4096 + initial_capacity_slots
    /// * 64` bytes, the header is initialized, the header page is
    /// `msync`'d, and madvise hints are applied.
    pub fn open(
        path: impl AsRef<Path>,
        shard_uuid: [u8; 16],
        initial_capacity_slots: u64,
    ) -> Result<Self, ArenaOpenError> {
        if initial_capacity_slots == 0 {
            return Err(ArenaOpenError::InitialCapacityZero);
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;

        let metadata = file.metadata()?;
        if metadata.len() == 0 {
            Self::create_new(file, shard_uuid, initial_capacity_slots)
        } else {
            Self::open_existing(file, shard_uuid)
        }
    }

    fn create_new(
        file: File,
        shard_uuid: [u8; 16],
        initial_capacity_slots: u64,
    ) -> Result<Self, ArenaOpenError> {
        let file_size = HEADER_LEN + (initial_capacity_slots as usize) * SLOT_SIZE;
        let fd = file.as_raw_fd();

        // SAFETY: fd is valid (we own `file`). offset=0, len=file_size,
        // mode=0 are all valid arguments. fallocate with mode 0 grows the
        // file's reported size.
        let rc = unsafe { libc::fallocate(fd, 0, 0, file_size as libc::off_t) };
        if rc != 0 {
            return Err(ArenaOpenError::FallocateFailed(io::Error::last_os_error()));
        }

        // SAFETY: `fd` is valid (owned by `file`, kept alive past the mmap) and
        // `file_size` is exactly the length just grown via fallocate above, so
        // the mapping covers only backed pages.
        let base = unsafe { mmap_rw(fd, file_size)? };
        apply_madvise(base, file_size);

        // Write the header into the mmap region.
        let header = HeaderRaw {
            magic: HEADER_MAGIC,
            shard_uuid,
            vector_dim: VECTOR_DIM as u32,
            slot_count_capacity: initial_capacity_slots,
            slot_count_in_use: 0,
            embedding_model_fp_active: [0; 16],
            created_at_unix_nanos: unix_nanos_now(),
            last_grow_at_unix_nanos: 0,
            slot_size: SLOT_SIZE as u32,
            header_crc32c: 0,
            reserved: [0; 4016],
        };

        // SAFETY: `base` points to the start of a `file_size`-byte mmap;
        // we cast the first `HEADER_LEN` bytes to a `&mut HeaderRaw`. The
        // alignment requirement is 8 bytes, satisfied by mmap's page
        // alignment (4096). No other reference into the mmap exists yet.
        unsafe {
            let header_ptr = base.as_ptr() as *mut HeaderRaw;
            *header_ptr = header;
            (*header_ptr).header_crc32c = compute_header_crc(&*header_ptr);
        }

        // Durably persist the header so a crash before the first slot
        // write doesn't leave a corrupt file.
        // SAFETY: header lives at offset 0..HEADER_LEN of the mmap.
        let rc = unsafe { libc::msync(base.as_ptr() as *mut c_void, HEADER_LEN, libc::MS_SYNC) };
        if rc != 0 {
            // We have an mmap but a durability gap. Bubble the error up;
            // the partial file will be cleaned up by the caller (or left
            // for recovery).
            unsafe { libc::munmap(base.as_ptr() as *mut c_void, file_size) };
            return Err(ArenaOpenError::Io(io::Error::last_os_error()));
        }

        Ok(Self {
            file: Arc::new(file),
            capture: Arc::default(),
            base,
            file_size,
            capacity_slots: initial_capacity_slots,
            shard_uuid,
        })
    }

    fn open_existing(file: File, expected_shard_uuid: [u8; 16]) -> Result<Self, ArenaOpenError> {
        let metadata = file.metadata()?;
        let file_size_u64 = metadata.len();
        if file_size_u64 < HEADER_LEN as u64 {
            return Err(ArenaOpenError::FileTooSmall {
                size: file_size_u64,
            });
        }
        let file_size = usize::try_from(file_size_u64).map_err(|_| {
            ArenaOpenError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "file size overflows usize",
            ))
        })?;

        let fd = file.as_raw_fd();
        // SAFETY: `fd` is valid (owned by `file`, kept alive past the mmap) and
        // `file_size` is the existing file's length, so the mapping covers only
        // backed pages.
        let base = unsafe { mmap_rw(fd, file_size)? };
        apply_madvise(base, file_size);

        // SAFETY: header lives at offset 0..HEADER_LEN of an mmap of length
        // file_size ≥ HEADER_LEN. The cast to `*const HeaderRaw` is sound
        // because the byte layout matches and alignment (8) is satisfied.
        let header_view = unsafe { &*(base.as_ptr() as *const HeaderRaw) };

        // Snapshot every header field we'll inspect *before* taking any
        // path that might munmap. After munmap, `header_view` is dangling,
        // so we can't reference it from the error tuple — that would be
        // use-after-free.
        let magic = header_view.magic;
        let vector_dim = header_view.vector_dim;
        let slot_size = header_view.slot_size;
        let stored_crc = header_view.header_crc32c;
        let actual_crc = compute_header_crc(header_view);
        let header_shard_uuid = header_view.shard_uuid;
        let capacity_slots = header_view.slot_count_capacity;

        // Helper to unmap before bailing out.
        let unmap_then = |err: ArenaOpenError| -> ArenaOpenError {
            // SAFETY: base/file_size came from `mmap_rw` above; nothing else
            // references this mapping.
            unsafe { libc::munmap(base.as_ptr() as *mut c_void, file_size) };
            err
        };

        if magic != HEADER_MAGIC {
            return Err(unmap_then(ArenaOpenError::InvalidMagic(magic)));
        }

        if stored_crc != actual_crc {
            return Err(unmap_then(ArenaOpenError::HeaderCrcMismatch {
                expected: stored_crc,
                actual: actual_crc,
            }));
        }

        if vector_dim != VECTOR_DIM as u32 {
            return Err(unmap_then(ArenaOpenError::BadVectorDim {
                expected: VECTOR_DIM as u32,
                found: vector_dim,
            }));
        }
        if slot_size != SLOT_SIZE as u32 {
            return Err(unmap_then(ArenaOpenError::BadSlotSize {
                expected: SLOT_SIZE as u32,
                found: slot_size,
            }));
        }
        if header_shard_uuid != expected_shard_uuid {
            return Err(unmap_then(ArenaOpenError::ShardUuidMismatch {
                expected: expected_shard_uuid,
                found: header_shard_uuid,
            }));
        }

        let expected_file_size = capacity_slots
            .checked_mul(SLOT_SIZE as u64)
            .and_then(|bytes| bytes.checked_add(HEADER_LEN as u64));
        if capacity_slots == 0 || expected_file_size != Some(file_size_u64) {
            return Err(unmap_then(ArenaOpenError::FileSizeInconsistent {
                capacity_slots,
                file_size: file_size_u64,
            }));
        }

        let shard_uuid = header_shard_uuid;

        Ok(Self {
            file: Arc::new(file),
            capture: Arc::default(),
            base,
            file_size,
            capacity_slots,
            shard_uuid,
        })
    }

    /// Number of slots the arena can address (header's `slot_count_capacity`).
    #[must_use]
    pub fn capacity_slots(&self) -> u64 {
        self.capacity_slots
    }

    /// The shard UUID stored in the header.
    #[must_use]
    pub fn shard_uuid(&self) -> [u8; 16] {
        self.shard_uuid
    }

    /// Embedding dimension declared in the arena header.
    #[must_use]
    pub fn vector_dim(&self) -> u32 {
        // SAFETY: header lives at offset 0..HEADER_LEN of an mmap of
        // length file_size >= HEADER_LEN, validated at open. The cast
        // matches the byte layout and alignment (8) is satisfied by the
        // mmap's page alignment.
        unsafe { (*(self.base.as_ptr() as *const HeaderRaw)).vector_dim }
    }

    /// The shard's bound embedding model, or `None` before binding.
    #[must_use]
    pub fn embedding_model_fp_active(&self) -> Option<[u8; 16]> {
        // SAFETY: header lives at offset 0..HEADER_LEN of an mmap of
        // length file_size >= HEADER_LEN, validated at open. The cast
        // matches the byte layout and alignment (8) is satisfied by the
        // mmap's page alignment.
        let fp = unsafe { (*(self.base.as_ptr() as *const HeaderRaw)).embedding_model_fp_active };
        if fp == NO_MODEL_BOUND {
            return None;
        }
        Some(fp)
    }

    /// Bind the shard's embedding model and report the binding.
    ///
    /// An unbound arena records the first real model offered. A bound arena
    /// keeps its model. The binding records the shard's model independently
    /// of the metadata-only slot layout.
    ///
    /// Returns the model the arena holds, or `None` when it holds none
    /// and `fp` is the [`NO_MODEL_BOUND`] sentinel, which cannot be
    /// recorded. The record is durable before this returns.
    pub fn bind_embedding_model(
        &mut self,
        fp: [u8; 16],
    ) -> Result<Option<[u8; 16]>, ArenaBindError> {
        match self.embedding_model_fp_active() {
            Some(active) => return Ok(Some(active)),
            None if fp == NO_MODEL_BOUND => return Ok(None),
            None => {}
        }

        self.preserve_header();

        // SAFETY: header lives at offset 0..HEADER_LEN; we hold &mut self,
        // so no other reference into the mmap exists.
        unsafe {
            let header_ptr = self.base.as_ptr() as *mut HeaderRaw;
            (*header_ptr).embedding_model_fp_active = fp;
            (*header_ptr).header_crc32c = compute_header_crc(&*header_ptr);
        }

        // SAFETY: header lives at offset 0..HEADER_LEN of the mmap.
        let rc =
            unsafe { libc::msync(self.base.as_ptr() as *mut c_void, HEADER_LEN, libc::MS_SYNC) };
        if rc != 0 {
            return Err(ArenaBindError::MsyncFailed(io::Error::last_os_error()));
        }
        Ok(Some(fp))
    }

    /// Open a capture boundary while the arena has no mutable borrow. The
    /// caller can send the returned handle to a blocking pool to finish it.
    pub fn begin_capture(&self, target: File) -> io::Result<ImageCapture> {
        self.capture
            .begin(self.file.try_clone()?, target, |_, _| false)
    }

    fn preserve_header(&self) {
        self.capture.write(0..HEADER_LEN as u64, || {});
    }

    /// Prepare a blocking flush of the arena's current extent. A separate shared
    /// mapping pins that extent while the reactor may grow or drop its mapping.
    pub fn msync_task(&self) -> impl FnOnce() -> io::Result<()> + Send + 'static {
        let file = Arc::clone(&self.file);
        let len = self.file_size;
        move || {
            // SAFETY: the open file owns at least this extent. Arena growth
            // only extends the file. The mapping is used only for the syscall.
            let base = unsafe { mmap_rw(file.as_raw_fd(), len) }.map_err(io::Error::other)?;
            // SAFETY: this task keeps the mapping alive until the flush returns.
            let result = unsafe { sync_mapping(base, len) };
            // SAFETY: this task exclusively owns the mapping returned above.
            unsafe { libc::munmap(base.as_ptr().cast(), len) };
            result
        }
    }

    /// Flush all dirty pages in the current arena extent to stable storage.
    pub fn msync_all(&self) -> io::Result<()> {
        // SAFETY: a shared borrow keeps the arena mapping alive and prevents remap.
        unsafe { sync_mapping(self.base, self.file_size) }
    }

    /// Read a slot.
    ///
    /// # Panics
    /// Panics if `idx >= capacity_slots()`.
    #[must_use]
    pub fn slot(&self, idx: u64) -> &Slot {
        assert!(
            idx < self.capacity_slots,
            "slot index {idx} out of range (capacity = {})",
            self.capacity_slots
        );
        let off = HEADER_LEN + (idx as usize) * SLOT_SIZE;
        // SAFETY: idx is bounds-checked, so off + SLOT_SIZE ≤ file_size.
        // SLOT_SIZE (64) and SLOT_ALIGN (64) are the layout values
        // matching the file format. The pointer at this offset is 64-byte
        // aligned because HEADER_LEN (4096) and SLOT_SIZE (64) are both
        // multiples of 64.
        unsafe {
            let ptr = self.base.as_ptr().add(off) as *const Slot;
            &*ptr
        }
    }

    /// Mutable slot access. Single-writer per shard is enforced by `&mut self`.
    ///
    /// # Panics
    /// Panics if `idx >= capacity_slots()`.
    pub fn slot_mut(&mut self, idx: u64) -> &mut Slot {
        assert!(
            idx < self.capacity_slots,
            "slot index {idx} out of range (capacity = {})",
            self.capacity_slots
        );
        let off = HEADER_LEN + (idx as usize) * SLOT_SIZE;
        self.capture
            .write(off as u64..(off + SLOT_SIZE) as u64, || {});
        // SAFETY: idx is bounds-checked, so off + SLOT_SIZE ≤ file_size.
        // We hold `&mut self`, so no other reference into the mmap exists.
        unsafe {
            let ptr = self.base.as_ptr().add(off) as *mut Slot;
            &mut *ptr
        }
    }

    /// Mark an occupied slot hard-forgotten when its version matches.
    ///
    /// The arena holds metadata only. Sealed payload deletion happens in redb.
    /// Returns false for an out-of-range, free or stale slot; repeating the
    /// marker at the same version is idempotent.
    pub fn hard_forget_slot(&mut self, slot_idx: u64, expected_version: u32) -> bool {
        if slot_idx >= self.capacity_slots {
            return false;
        }
        let slot = self.slot_mut(slot_idx);
        if !slot.is_occupied() || slot.metadata.slot_version != expected_version {
            return false;
        }
        slot.set_flag(
            crate::arena::slot::flags::TOMBSTONED | crate::arena::slot::flags::HARD_FORGOTTEN,
            true,
        );
        slot.refresh_crc();
        true
    }

    /// Grow the arena to (at least) `new_capacity_slots`.
    ///
    /// No-op at the current capacity. Returns `ShrinkRequested` if asked to shrink.
    ///
    /// On success: file extended via `fallocate`, mapping resized via
    /// `mremap(MREMAP_MAYMOVE)`, header's `slot_count_capacity` and
    /// `last_grow_at_unix_nanos` updated, header CRC refreshed, header page
    /// `msync`'d so the new capacity survives a crash.
    pub fn grow_to(&mut self, new_capacity_slots: u64) -> Result<(), ArenaGrowError> {
        if new_capacity_slots == self.capacity_slots {
            return Ok(());
        }
        if new_capacity_slots < self.capacity_slots {
            return Err(ArenaGrowError::ShrinkRequested {
                current: self.capacity_slots,
                requested: new_capacity_slots,
            });
        }

        let new_file_size = HEADER_LEN + (new_capacity_slots as usize) * SLOT_SIZE;
        let fd = self.file.as_raw_fd();

        // Growth extends past the captured extent. Only the header changes
        // within that extent.
        self.preserve_header();

        // 1. Extend file via fallocate.
        // SAFETY: fd is valid; offset=0, len=new_file_size are non-negative.
        let rc = unsafe { libc::fallocate(fd, 0, 0, new_file_size as libc::off_t) };
        if rc != 0 {
            return Err(ArenaGrowError::FallocateFailed(io::Error::last_os_error()));
        }

        // 2. mremap.
        // SAFETY: self.base is a valid mmap returned by mmap_rw; old length
        // is self.file_size; new length is new_file_size > old length.
        // MREMAP_MAYMOVE allows the kernel to relocate if needed.
        let raw = unsafe {
            libc::mremap(
                self.base.as_ptr() as *mut c_void,
                self.file_size,
                new_file_size,
                libc::MREMAP_MAYMOVE,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(ArenaGrowError::MremapFailed(io::Error::last_os_error()));
        }
        // SAFETY: mremap returned non-MAP_FAILED, so raw is a valid pointer.
        let new_base =
            NonNull::new(raw.cast()).expect("mremap returned non-null on successful return");
        self.base = new_base;
        self.file_size = new_file_size;
        self.capacity_slots = new_capacity_slots;

        // 3. Update the header (capacity, last_grow_at, CRC).
        // SAFETY: header lives at offset 0..HEADER_LEN; we hold &mut self.
        unsafe {
            let header_ptr = self.base.as_ptr() as *mut HeaderRaw;
            (*header_ptr).slot_count_capacity = new_capacity_slots;
            (*header_ptr).last_grow_at_unix_nanos = unix_nanos_now();
            (*header_ptr).header_crc32c = compute_header_crc(&*header_ptr);
        }

        // 4. Re-apply madvise hints (the new region's pages don't inherit
        // them on every kernel). Errors are non-fatal.
        apply_madvise(self.base, self.file_size);

        // 5. msync the header page.
        // SAFETY: header lives at offset 0..HEADER_LEN of the new mmap.
        let rc =
            unsafe { libc::msync(self.base.as_ptr() as *mut c_void, HEADER_LEN, libc::MS_SYNC) };
        if rc != 0 {
            return Err(ArenaGrowError::MsyncFailed(io::Error::last_os_error()));
        }

        Ok(())
    }
}

impl core::fmt::Debug for ArenaFile {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // Don't print the raw mmap pointer — readers shouldn't depend on its
        // value, and it's not useful for diagnostics.
        f.debug_struct("ArenaFile")
            .field("shard_uuid", &self.shard_uuid)
            .field("capacity_slots", &self.capacity_slots)
            .field("file_size", &self.file_size)
            .finish()
    }
}

impl Drop for ArenaFile {
    fn drop(&mut self) {
        // SAFETY: base/file_size are the values from the most recent open or
        // grow_to. munmap consumes the mapping; the File closes on its own
        // Drop afterwards.
        unsafe { libc::munmap(self.base.as_ptr() as *mut c_void, self.file_size) };
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

unsafe fn sync_mapping(base: NonNull<u8>, len: usize) -> io::Result<()> {
    #[cfg(test)]
    MSYNC_ALL_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);

    // SAFETY: the caller holds the full mapping live for this synchronous call.
    if unsafe { libc::msync(base.as_ptr().cast(), len, libc::MS_SYNC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// `mmap` with `PROT_READ | PROT_WRITE | MAP_SHARED` over a file extent.
///
/// # Safety
/// `fd` must be a valid open file descriptor opened with read+write access,
/// and `len` must be within the file's current size.
unsafe fn mmap_rw(fd: i32, len: usize) -> Result<NonNull<u8>, ArenaOpenError> {
    let raw = libc::mmap(
        core::ptr::null_mut(),
        len,
        libc::PROT_READ | libc::PROT_WRITE,
        libc::MAP_SHARED,
        fd,
        0,
    );
    if raw == libc::MAP_FAILED {
        return Err(ArenaOpenError::MmapFailed(io::Error::last_os_error()));
    }
    Ok(NonNull::new(raw.cast()).expect("mmap returned non-null on successful return"))
}

/// Apply madvise hints (`MADV_RANDOM`, `MADV_DONTDUMP`) to the
/// arena region. Failures are non-fatal hints; logged at warn.
fn apply_madvise(base: NonNull<u8>, len: usize) {
    // SAFETY: base/len describe a live mmap region.
    unsafe {
        if libc::madvise(base.as_ptr() as *mut c_void, len, libc::MADV_RANDOM) != 0 {
            tracing::warn!(
                error = %io::Error::last_os_error(),
                "madvise(MADV_RANDOM) failed (non-fatal)"
            );
        }
        if libc::madvise(base.as_ptr() as *mut c_void, len, libc::MADV_DONTDUMP) != 0 {
            tracing::warn!(
                error = %io::Error::last_os_error(),
                "madvise(MADV_DONTDUMP) failed (non-fatal)"
            );
        }
    }
}

/// CRC32C over every header field before the checksum.
fn compute_header_crc(header: &HeaderRaw) -> u32 {
    let bytes: &[u8] = bytemuck::bytes_of(header);
    crc32c::crc32c(&bytes[0..HEADER_CRC_COVERAGE_END])
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

// Tests in this module open files and call mmap/mremap/msync/fallocate/
// pwritev2 — none of which miri shims. Gated behind `not(miri)` so the
// crate compiles + runs under miri (the syscall-free tests in other
// modules still run).
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::arena::slot::flags;
    use std::io::{Seek, SeekFrom, Write};

    fn uuid(byte: u8) -> [u8; 16] {
        [byte; 16]
    }

    fn open_fresh(dir: &tempfile::TempDir, capacity: u64) -> ArenaFile {
        ArenaFile::open(dir.path().join("arena.bin"), uuid(1), capacity).expect("open fresh")
    }

    #[test]
    fn capture_preserves_copied_and_uncopied_slots_and_the_header_before_growth() {
        use std::os::unix::fs::MetadataExt;

        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, DEFAULT_INITIAL_CAPACITY_SLOTS);
        let block = arena.file.metadata().unwrap().blksize() as usize;
        let first_slot_end = HEADER_LEN + SLOT_SIZE;
        let copied_chunks = first_slot_end.div_ceil(block);
        let uncopied = (copied_chunks * block - HEADER_LEN).div_ceil(SLOT_SIZE) as u64;
        if uncopied >= arena.capacity_slots() {
            arena.grow_to(uncopied + 1).unwrap();
        }
        let capacity = arena.capacity_slots();
        arena.slot_mut(0).metadata.slot_version = 1;
        arena.slot_mut(uncopied).metadata.slot_version = 2;
        let expected = std::fs::read(dir.path().join("arena.bin")).unwrap();
        let image = dir.path().join("captured.bin");
        let capture = arena.begin_capture(File::create(&image).unwrap()).unwrap();
        let mut copied = 0;
        capture
            .finish_with(|| {
                copied += 1;
                if copied == copied_chunks {
                    arena.slot_mut(0).metadata.slot_version += 1;
                    arena.slot_mut(uncopied).metadata.slot_version += 1;
                    arena.grow_to(capacity + 1).unwrap();
                    arena.bind_embedding_model(uuid(2)).unwrap();
                    arena.slot_mut(capacity).metadata.slot_version = 1;
                }
            })
            .unwrap();

        assert_eq!(std::fs::read(&image).unwrap(), expected);
        let captured = ArenaFile::open(&image, uuid(1), capacity).unwrap();
        assert_eq!(captured.capacity_slots(), capacity);
        assert_eq!(captured.embedding_model_fp_active(), None);
    }

    #[test]
    fn a_capture_image_is_the_arena_at_its_start_while_writers_continue() {
        use std::sync::mpsc::sync_channel;

        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, DEFAULT_INITIAL_CAPACITY_SLOTS);
        let capacity = arena.capacity_slots();
        for idx in 0..capacity {
            let slot = arena.slot_mut(idx);
            slot.metadata.slot_version = u32::try_from(idx + 1).unwrap();
            slot.refresh_crc();
        }
        let image = dir.path().join("captured.bin");
        let capture = arena.begin_capture(File::create(&image).unwrap()).unwrap();
        let reference = dir.path().join("reference.bin");
        // The writer has not resumed since begin_capture.
        std::fs::copy(dir.path().join("arena.bin"), &reference).unwrap();
        std::thread::scope(|scope| {
            let (step_tx, step_rx) = sync_channel(0);
            let (changed_tx, changed_rx) = sync_channel(0);
            let copier = scope.spawn(move || {
                changed_rx.recv().unwrap();
                capture
                    .finish_with(|| {
                        step_tx.send(()).unwrap();
                        changed_rx.recv().unwrap();
                    })
                    .unwrap();
            });
            let mut idx = capacity;
            loop {
                idx = idx.checked_sub(1).unwrap_or(capacity - 1);
                let slot = arena.slot_mut(idx);
                slot.metadata.slot_version += 1;
                slot.refresh_crc();
                arena.grow_to(arena.capacity_slots() + 1).unwrap();
                changed_tx.send(()).unwrap();
                if step_rx.recv().is_err() {
                    break;
                }
            }
            copier.join().unwrap();
        });
        let captured = ArenaFile::open(&image, uuid(1), capacity).unwrap();
        let expected = ArenaFile::open(&reference, uuid(1), capacity).unwrap();
        assert_eq!(captured.capacity_slots(), expected.capacity_slots());
        for idx in 0..capacity {
            assert_eq!(
                bytemuck::bytes_of(captured.slot(idx)),
                bytemuck::bytes_of(expected.slot(idx))
            );
        }
        assert_eq!(
            std::fs::read(image).unwrap(),
            std::fs::read(reference).unwrap()
        );
    }

    // ---- Open / create paths ---------------------------------------------

    #[test]
    fn create_new_arena_has_correct_size_and_capacity() {
        let dir = tempfile::tempdir().unwrap();
        let arena = open_fresh(&dir, 1024);
        assert_eq!(arena.capacity_slots(), 1024);
        assert_eq!(arena.shard_uuid(), uuid(1));

        let metadata = std::fs::metadata(dir.path().join("arena.bin")).unwrap();
        assert_eq!(metadata.len(), HEADER_LEN as u64 + 1024 * SLOT_SIZE as u64);
    }

    #[test]
    fn reopen_preserves_uuid_and_capacity() {
        let dir = tempfile::tempdir().unwrap();
        {
            let arena = open_fresh(&dir, 32);
            assert_eq!(arena.capacity_slots(), 32);
        }
        let arena = ArenaFile::open(dir.path().join("arena.bin"), uuid(1), 1024).unwrap();
        assert_eq!(arena.capacity_slots(), 32);
        assert_eq!(arena.shard_uuid(), uuid(1));
    }

    #[test]
    fn open_with_wrong_uuid_returns_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        drop(open_fresh(&dir, 16));
        let err = ArenaFile::open(dir.path().join("arena.bin"), uuid(2), 16).unwrap_err();
        match err {
            ArenaOpenError::ShardUuidMismatch { expected, found } => {
                assert_eq!(expected, uuid(2));
                assert_eq!(found, uuid(1));
            }
            other => panic!("expected ShardUuidMismatch, got {other:?}"),
        }
    }

    #[test]
    fn open_with_corrupted_magic_returns_invalid_magic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        drop(open_fresh(&dir, 8));
        let mut f = OpenOptions::new().write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&[0xFF, 0xFF, 0xFF, 0xFF]).unwrap();
        drop(f);

        let err = ArenaFile::open(&path, uuid(1), 8).unwrap_err();
        assert!(
            matches!(err, ArenaOpenError::InvalidMagic([0xFF, 0xFF, 0xFF, 0xFF])),
            "got {err:?}"
        );
    }

    #[test]
    fn open_rejects_an_arena_missing_its_last_byte() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        drop(open_fresh(&dir, 8));
        let file = OpenOptions::new().write(true).open(&path).unwrap();
        let truncated_size = file.metadata().unwrap().len() - 1;
        file.set_len(truncated_size).unwrap();
        drop(file);

        let err = ArenaFile::open(&path, uuid(1), 8).unwrap_err();
        assert!(matches!(
            err,
            ArenaOpenError::FileSizeInconsistent { capacity_slots: 8, file_size }
                if file_size == truncated_size
        ));
    }

    #[test]
    fn open_with_wrong_vector_dim_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        drop(open_fresh(&dir, 8));
        patch_field_and_refresh_crc(
            &path,
            core::mem::offset_of!(HeaderRaw, vector_dim) as u64,
            &(512u32).to_le_bytes(),
        );

        let err = ArenaFile::open(&path, uuid(1), 8).unwrap_err();
        match err {
            ArenaOpenError::BadVectorDim { expected, found } => {
                assert_eq!(found, 512);
                assert_eq!(expected, VECTOR_DIM as u32);
            }
            other => panic!("expected BadVectorDim, got {other:?}"),
        }
    }

    #[test]
    fn fresh_arena_declares_the_build_vector_width() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        {
            let arena = open_fresh(&dir, 8);
            assert_eq!(arena.vector_dim() as usize, VECTOR_DIM);
        }
        let arena = ArenaFile::open(&path, uuid(1), 8).unwrap();
        assert_eq!(arena.vector_dim() as usize, VECTOR_DIM);
    }

    #[test]
    fn a_header_width_that_does_not_match_the_build_is_refused_not_reinterpreted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        {
            let mut arena = open_fresh(&dir, 8);
            let slot = arena.slot_mut(0);
            slot.metadata.slot_version = 1;
            slot.metadata.flags = flags::OCCUPIED;
            slot.refresh_crc();
        }
        // Dimension is validated even without a vector region.
        patch_field_and_refresh_crc(
            &path,
            core::mem::offset_of!(HeaderRaw, vector_dim) as u64,
            &(192u32).to_le_bytes(),
        );

        let err = ArenaFile::open(&path, uuid(1), 8).unwrap_err();
        match err {
            ArenaOpenError::BadVectorDim { expected, found } => {
                assert_eq!(found, 192);
                assert_eq!(expected, VECTOR_DIM as u32);
            }
            other => panic!("expected BadVectorDim, got {other:?}"),
        }

        // Refusal preserves the metadata bytes at the current stride.
        let raw = std::fs::read(&path).unwrap();
        assert_eq!(&raw[HEADER_LEN..HEADER_LEN + 4], &1u32.to_le_bytes());
    }

    #[test]
    fn fresh_arena_claims_no_embedding_model() {
        let dir = tempfile::tempdir().unwrap();
        let arena = open_fresh(&dir, 8);
        assert_eq!(arena.embedding_model_fp_active(), None);
    }

    #[test]
    fn an_empty_arena_takes_the_model_offered_and_keeps_it_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        {
            let mut arena = ArenaFile::open(&path, uuid(1), 8).expect("create");
            let held = arena
                .bind_embedding_model([0xAB; 16])
                .expect("an empty arena takes the model offered");
            assert_eq!(held, Some([0xAB; 16]));
            assert_eq!(arena.embedding_model_fp_active(), Some([0xAB; 16]));
        }
        // Binding refreshed the header CRC, so the reopen validates.
        let arena = ArenaFile::open(&path, uuid(1), 8).expect("reopen");
        assert_eq!(arena.embedding_model_fp_active(), Some([0xAB; 16]));
    }

    #[test]
    fn a_bound_arena_reports_its_own_model_and_ignores_another() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 8);
        arena.bind_embedding_model([0xAB; 16]).expect("first");

        let held = arena
            .bind_embedding_model([0xCD; 16])
            .expect("a differing offer is reported, not an error");
        assert_eq!(
            held,
            Some([0xAB; 16]),
            "the held model is what the arena's vectors were produced by"
        );
        assert_eq!(
            arena.embedding_model_fp_active(),
            Some([0xAB; 16]),
            "a differing offer must not overwrite the held model"
        );
    }

    #[test]
    fn the_zero_sentinel_binds_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 8);
        assert_eq!(
            arena.bind_embedding_model(NO_MODEL_BOUND).expect("ok"),
            None
        );
        assert_eq!(arena.embedding_model_fp_active(), None);
    }

    #[test]
    fn open_with_wrong_slot_size_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        drop(open_fresh(&dir, 8));
        patch_field_and_refresh_crc(
            &path,
            core::mem::offset_of!(HeaderRaw, slot_size) as u64,
            &(4160u32).to_le_bytes(),
        );

        let err = ArenaFile::open(&path, uuid(1), 8).unwrap_err();
        match err {
            ArenaOpenError::BadSlotSize { expected, found } => {
                assert_eq!(found, 4160);
                assert_eq!(expected, SLOT_SIZE as u32);
            }
            other => panic!("expected BadSlotSize, got {other:?}"),
        }
    }

    #[test]
    fn open_with_corrupted_crc_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        drop(open_fresh(&dir, 8));
        // Flip the stored CRC without recomputing.
        let mut f = OpenOptions::new().write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(HEADER_CRC_COVERAGE_END as u64))
            .unwrap();
        f.write_all(&[0xFF, 0xFF, 0xFF, 0xFF]).unwrap();
        drop(f);

        let err = ArenaFile::open(&path, uuid(1), 8).unwrap_err();
        assert!(
            matches!(err, ArenaOpenError::HeaderCrcMismatch { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn initial_capacity_zero_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let err = ArenaFile::open(dir.path().join("arena.bin"), uuid(1), 0).unwrap_err();
        assert!(
            matches!(err, ArenaOpenError::InitialCapacityZero),
            "got {err:?}"
        );
    }

    // ---- Slot read/write -------------------------------------------------

    #[test]
    fn fresh_slots_are_all_free() {
        let dir = tempfile::tempdir().unwrap();
        let arena = open_fresh(&dir, 16);
        for idx in 0..16 {
            let s = arena.slot(idx);
            assert!(!s.is_occupied(), "slot {idx} should be free");
        }
    }

    #[test]
    fn write_then_reopen_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        {
            let mut arena = ArenaFile::open(&path, uuid(7), 16).expect("create");
            let s = arena.slot_mut(3);
            s.metadata.slot_version = 42;
            s.metadata.flags = flags::OCCUPIED;
            s.metadata.created_at_unix_nanos = 1_700_000_000_000_000_000;
            s.metadata.last_modified_at_unix_nanos = 1_700_000_000_000_000_001;
            s.metadata.embedding_model_fp_short = [0xAB; 16];
            s.refresh_crc();
        }
        // Reopen; verify the slot survived across the unmap+remap.
        let arena = ArenaFile::open(&path, uuid(7), 16).expect("reopen");
        let s = arena.slot(3);
        assert!(s.is_valid(), "CRC must verify after reopen");
        assert!(s.is_occupied());
        assert_eq!(s.metadata.slot_version, 42);
        assert_eq!(s.metadata.embedding_model_fp_short, [0xAB; 16]);
    }

    #[test]
    fn writes_to_disjoint_slots_do_not_alias() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 16);
        arena.slot_mut(0).metadata.slot_version = 1;
        arena.slot_mut(7).metadata.slot_version = 7;
        arena.slot_mut(15).metadata.slot_version = 15;
        assert_eq!(arena.slot(0).metadata.slot_version, 1);
        assert_eq!(arena.slot(7).metadata.slot_version, 7);
        assert_eq!(arena.slot(15).metadata.slot_version, 15);
        assert_eq!(arena.slot(1).metadata.slot_version, 0);
    }

    #[test]
    #[should_panic(expected = "slot index 16 out of range (capacity = 16)")]
    fn out_of_range_slot_panics() {
        let dir = tempfile::tempdir().unwrap();
        let arena = open_fresh(&dir, 16);
        let _ = arena.slot(16);
    }

    // ---- Live hard-forget markers ----------------------------------------

    /// Populate slot `idx` as an occupied memory at `version` with a
    /// model fingerprint, mirroring metadata written by WAL recovery.
    fn occupy_slot(arena: &mut ArenaFile, idx: u64, version: u32) {
        let s = arena.slot_mut(idx);
        s.metadata.slot_version = version;
        s.metadata.flags = flags::OCCUPIED;
        s.metadata.embedding_model_fp_short = [0xCD; 16];
        s.refresh_crc();
    }

    #[test]
    fn hard_forget_marks_occupied_matching_slot() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 16);
        occupy_slot(&mut arena, 5, 3);

        let zeroed = arena.hard_forget_slot(5, 3);
        assert!(zeroed, "occupied slot at matching version must be marked");

        let s = arena.slot(5);
        assert!(s.is_hard_forgotten(), "HARD_FORGOTTEN flag must be set");
        assert!(s.is_tombstoned(), "TOMBSTONED flag must be set");
        assert!(s.is_valid(), "CRC must be refreshed after marking");
    }

    #[test]
    fn hard_forget_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        {
            let mut arena = ArenaFile::open(&path, uuid(1), 16).unwrap();
            occupy_slot(&mut arena, 2, 9);
            assert!(arena.hard_forget_slot(2, 9));
        }
        // The marker survives unmap and remap.
        let arena = ArenaFile::open(&path, uuid(1), 16).unwrap();
        let s = arena.slot(2);
        assert!(s.is_hard_forgotten());
        assert!(s.is_valid());
    }

    #[test]
    fn hard_forget_version_mismatch_is_noop() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 16);
        occupy_slot(&mut arena, 5, 7); // slot now holds version 7

        // A stale FORGET for version 3 (a newer memory reclaimed the slot)
        // must not touch the live data — invariant #4.
        let zeroed = arena.hard_forget_slot(5, 3);
        assert!(!zeroed, "version mismatch must be a no-op");

        let s = arena.slot(5);
        assert!(s.is_occupied());
        assert!(!s.is_hard_forgotten());
        assert_eq!(s.metadata.embedding_model_fp_short, [0xCD; 16]);
        assert_eq!(s.metadata.slot_version, 7);
        assert!(s.is_valid());
    }

    #[test]
    fn hard_forget_free_slot_is_noop() {
        // A same-run memory has no arena slot: its slot() index resolves to
        // a free slot, which must not be mutated.
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 16);
        assert!(!arena.hard_forget_slot(4, 0));
        assert!(!arena.slot(4).is_occupied());
    }

    #[test]
    fn hard_forget_out_of_range_is_noop() {
        // A same-run memory's slot() index can exceed arena capacity; that
        // must be a no-op, not a panic.
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 16);
        assert!(!arena.hard_forget_slot(9999, 0));
    }

    // ---- Grow ------------------------------------------------------------

    #[test]
    fn grow_to_doubles_capacity_and_file_size() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        let mut arena = ArenaFile::open(&path, uuid(1), 16).unwrap();
        arena.grow_to(32).unwrap();
        assert_eq!(arena.capacity_slots(), 32);
        let metadata = std::fs::metadata(&path).unwrap();
        assert_eq!(metadata.len(), HEADER_LEN as u64 + 32 * SLOT_SIZE as u64);
    }

    #[test]
    fn grow_to_same_capacity_is_noop() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 16);
        arena.grow_to(16).unwrap();
        assert_eq!(arena.capacity_slots(), 16);
    }

    #[test]
    fn grow_to_smaller_returns_shrink_error() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 16);
        let err = arena.grow_to(8).unwrap_err();
        assert!(
            matches!(
                err,
                ArenaGrowError::ShrinkRequested {
                    current: 16,
                    requested: 8
                }
            ),
            "got {err:?}"
        );
        assert_eq!(arena.capacity_slots(), 16, "shrink request must not mutate");
    }

    #[test]
    fn grow_preserves_existing_slot_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        let mut arena = ArenaFile::open(&path, uuid(2), 16).unwrap();
        // Write into slot 5, refresh CRC.
        {
            let s = arena.slot_mut(5);
            s.metadata.slot_version = 999;
            s.metadata.flags = flags::OCCUPIED;
            s.refresh_crc();
        }
        arena.grow_to(64).unwrap();
        let s = arena.slot(5);
        assert!(s.is_valid());
        assert_eq!(s.metadata.slot_version, 999);
    }

    #[test]
    fn grow_zeroes_new_slots() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 16);
        arena.grow_to(32).unwrap();
        for idx in 16..32 {
            let s = arena.slot(idx);
            assert!(!s.is_occupied(), "new slot {idx} must be free");
            assert_eq!(s.metadata.slot_version, 0);
        }
    }

    #[test]
    fn grow_persists_capacity_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        {
            let mut arena = ArenaFile::open(&path, uuid(3), 16).unwrap();
            arena.grow_to(64).unwrap();
        }
        let arena = ArenaFile::open(&path, uuid(3), 16).unwrap();
        assert_eq!(arena.capacity_slots(), 64);
    }

    // ---- Concurrency shape -----------------------------------------------

    #[test]
    fn two_slot_refs_coexist_through_shared_self() {
        // The arena's `slot()` API takes `&self`; this test compiling is the
        // proof that two `&Slot` references through `&self` can coexist (the
        // "concurrent reads of disjoint slots" check from the phase doc).
        fn check(arena: &ArenaFile) -> (&Slot, &Slot) {
            (arena.slot(0), arena.slot(1))
        }
        let dir = tempfile::tempdir().unwrap();
        let arena = open_fresh(&dir, 4);
        let (s0, s1) = check(&arena);
        let _ = (s0.is_occupied(), s1.is_occupied());
    }

    // ---- Drop / reopen smoke --------------------------------------------

    #[test]
    fn drop_then_open_same_path_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.bin");
        drop(ArenaFile::open(&path, uuid(9), 4).unwrap());
        let arena = ArenaFile::open(&path, uuid(9), 4).unwrap();
        assert_eq!(arena.capacity_slots(), 4);
    }

    // ---- Test helpers ---------------------------------------------------

    fn patch_field_and_refresh_crc(path: &std::path::Path, offset: u64, value: &[u8]) {
        // Read the full header, patch the field, recompute the CRC, write back.
        let mut bytes = std::fs::read(path).unwrap();
        bytes[offset as usize..offset as usize + value.len()].copy_from_slice(value);
        let crc = crc32c::crc32c(&bytes[0..HEADER_CRC_COVERAGE_END]);
        bytes[HEADER_CRC_COVERAGE_END..HEADER_CRC_COVERAGE_END + core::mem::size_of::<u32>()]
            .copy_from_slice(&crc.to_le_bytes());
        std::fs::write(path, &bytes).unwrap();
    }
}
