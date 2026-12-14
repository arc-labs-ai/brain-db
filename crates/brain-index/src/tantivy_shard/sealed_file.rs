use std::fmt;
use std::fs::File;
use std::io::{self, Write};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use tantivy::directory::{FileHandle, OwnedBytes};
use tantivy::HasLen;

use crate::{LexicalCipher, LexicalCipherError, LexicalFileBinding, LexicalRecordKind};

pub const FORMAT_MARKER: u16 = 1;
pub const CHUNK_LEN: usize = 64 * 1024;
const SEALED_OVERHEAD: usize = 4 + 12 + 16;
const MARKER_LEN: usize = 2;
const PREFIX_LEN: usize = MARKER_LEN + 16;
const HEADER_LEN: usize = PREFIX_LEN + SEALED_OVERHEAD;
const EXTENT_LEN: usize = 16;
const EOF_LEN: usize = EXTENT_LEN + SEALED_OVERHEAD;
const SEALED_CHUNK_LEN: usize = CHUNK_LEN + SEALED_OVERHEAD;

pub struct SealedFile {
    file: File,
    framing: SealedFraming,
    extent: FileExtent,
}

impl SealedFile {
    pub fn open(
        file: File,
        binding: LexicalFileBinding,
        cipher: Arc<dyn LexicalCipher>,
    ) -> io::Result<Self> {
        let disk_len = file.metadata()?.len();
        if disk_len < (HEADER_LEN + EOF_LEN) as u64 {
            return Err(invalid_data("truncated sealed lexical file"));
        }
        let framing = SealedFraming::read_header(&file, binding, cipher)?;
        let extent = framing.read_eof(&file, disk_len)?;
        Ok(Self {
            file,
            framing,
            extent,
        })
    }

    fn read_chunk(&self, index: usize, sealed: &mut [u8]) -> io::Result<Vec<u8>> {
        let plaintext_len = (self.len() - index * CHUNK_LEN).min(CHUNK_LEN);
        let sealed = &mut sealed[..plaintext_len + SEALED_OVERHEAD];
        self.file
            .read_exact_at(sealed, self.extent.chunk_offset(index)?)?;
        self.framing
            .open_record(chunk_record(index, plaintext_len), sealed, plaintext_len)
    }
}

impl fmt::Debug for SealedFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SealedFile")
            .field("plaintext_len", &self.len())
            .finish_non_exhaustive()
    }
}

impl HasLen for SealedFile {
    fn len(&self) -> usize {
        self.extent.plaintext_len
    }
}

impl FileHandle for SealedFile {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        if range.start > range.end || range.end > self.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sealed lexical read range is out of bounds",
            ));
        }
        if range.is_empty() {
            return Ok(OwnedBytes::empty());
        }

        let first = range.start / CHUNK_LEN;
        let last = (range.end - 1) / CHUNK_LEN;
        self.extent.chunk_offset(last)?;
        let mut sealed = vec![0; (self.len() - first * CHUNK_LEN).min(CHUNK_LEN) + SEALED_OVERHEAD];
        if first == last {
            let plaintext = self.read_chunk(first, &mut sealed)?;
            if range.len() == plaintext.len() {
                return Ok(OwnedBytes::new(plaintext));
            }
            let start = range.start % CHUNK_LEN;
            return Ok(OwnedBytes::new(
                plaintext[start..start + range.len()].to_vec(),
            ));
        }

        let mut plaintext = Vec::new();
        plaintext
            .try_reserve_exact(range.len())
            .map_err(io::Error::other)?;
        for index in first..=last {
            let chunk = self.read_chunk(index, &mut sealed)?;
            let base = index * CHUNK_LEN;
            let start = range.start.saturating_sub(base);
            let end = (range.end - base).min(chunk.len());
            plaintext.extend_from_slice(&chunk[start..end]);
        }
        Ok(OwnedBytes::new(plaintext))
    }
}

struct FileExtent {
    plaintext_len: usize,
    disk_len: u64,
}

impl FileExtent {
    fn new(total: u64, chunk_count: u64) -> io::Result<Self> {
        if chunk_count != total.div_ceil(CHUNK_LEN as u64) {
            return Err(invalid_data("invalid sealed lexical chunk count"));
        }
        let disk_len = chunk_count
            .checked_mul(SEALED_OVERHEAD as u64)
            .and_then(|overhead| overhead.checked_add(total))
            .and_then(|body| body.checked_add((HEADER_LEN + EOF_LEN) as u64))
            .ok_or_else(invalid_extent)?;
        let plaintext_len = usize::try_from(total).map_err(|_| invalid_extent())?;
        Ok(Self {
            plaintext_len,
            disk_len,
        })
    }

    fn chunk_offset(&self, index: usize) -> io::Result<u64> {
        (index as u64)
            .checked_mul(SEALED_CHUNK_LEN as u64)
            .and_then(|offset| offset.checked_add(HEADER_LEN as u64))
            .filter(|&offset| offset < self.disk_len - EOF_LEN as u64)
            .ok_or_else(invalid_extent)
    }
}

pub struct SealedFraming {
    binding: LexicalFileBinding,
    cipher: Arc<dyn LexicalCipher>,
}

impl SealedFraming {
    fn new(binding: LexicalFileBinding, cipher: Arc<dyn LexicalCipher>) -> io::Result<Self> {
        if binding.format_version() != FORMAT_MARKER {
            return Err(invalid_data("unsupported sealed lexical format"));
        }
        if cipher.sealed_overhead() != SEALED_OVERHEAD {
            return Err(cipher_error(LexicalCipherError::MalformedEnvelope));
        }
        binding
            .check_scope(cipher.identity(), cipher.scope())
            .map_err(cipher_error)?;
        Ok(Self { binding, cipher })
    }

    fn read_header(
        file: &File,
        binding: LexicalFileBinding,
        cipher: Arc<dyn LexicalCipher>,
    ) -> io::Result<Self> {
        let mut header = [0; HEADER_LEN];
        file.read_exact_at(&mut header, 0)?;
        if header[..MARKER_LEN] != FORMAT_MARKER.to_be_bytes() {
            return Err(invalid_data("unsupported sealed lexical format"));
        }
        let mut file_id = [0; 16];
        file_id.copy_from_slice(&header[MARKER_LEN..PREFIX_LEN]);
        let framing = Self::new(binding.with_file_id(file_id), cipher)?;
        framing.open_record(LexicalRecordKind::Header, &header[PREFIX_LEN..], 0)?;
        Ok(framing)
    }

    pub fn write_header(
        file: &mut File,
        binding: LexicalFileBinding,
        cipher: Arc<dyn LexicalCipher>,
    ) -> io::Result<Self> {
        let mut framing = Self::new(binding, cipher)?;
        let file_id = framing.cipher.new_file_id().map_err(cipher_error)?;
        framing.binding = framing.binding.with_file_id(file_id);
        let sealed = framing.seal_record(LexicalRecordKind::Header, &[])?;
        let mut header = [0; HEADER_LEN];
        header[..MARKER_LEN].copy_from_slice(&FORMAT_MARKER.to_be_bytes());
        header[MARKER_LEN..PREFIX_LEN].copy_from_slice(&file_id);
        header[PREFIX_LEN..].copy_from_slice(&sealed);
        file.write_all(&header)?;
        Ok(framing)
    }

    fn read_eof(&self, file: &File, disk_len: u64) -> io::Result<FileExtent> {
        let mut eof = [0; EOF_LEN];
        file.read_exact_at(&mut eof, disk_len - EOF_LEN as u64)?;
        let mut total = [0; 8];
        let mut count = [0; 8];
        total.copy_from_slice(&eof[..8]);
        count.copy_from_slice(&eof[8..EXTENT_LEN]);
        let total = u64::from_be_bytes(total);
        let chunk_count = u64::from_be_bytes(count);
        let kind = LexicalRecordKind::Eof {
            total_plaintext_len: total,
            chunk_count,
        };
        self.open_record(kind, &eof[EXTENT_LEN..], 0)?;
        let extent = FileExtent::new(total, chunk_count)?;
        if extent.disk_len != disk_len {
            return Err(invalid_extent());
        }
        Ok(extent)
    }

    pub fn seal_eof(&self, plaintext_len: usize) -> io::Result<([u8; EOF_LEN], u64)> {
        let total = plaintext_len as u64;
        let chunk_count = total.div_ceil(CHUNK_LEN as u64);
        let extent = FileExtent::new(total, chunk_count)?;
        let kind = LexicalRecordKind::Eof {
            total_plaintext_len: total,
            chunk_count,
        };
        let sealed = self.seal_record(kind, &[])?;
        let mut eof = [0; EOF_LEN];
        eof[..8].copy_from_slice(&total.to_be_bytes());
        eof[8..EXTENT_LEN].copy_from_slice(&chunk_count.to_be_bytes());
        eof[EXTENT_LEN..].copy_from_slice(&sealed);
        Ok((eof, extent.disk_len - EOF_LEN as u64))
    }

    pub fn seal_chunk(&self, index: usize, plaintext: &[u8]) -> io::Result<Vec<u8>> {
        self.seal_record(chunk_record(index, plaintext.len()), plaintext)
    }

    fn seal_record(&self, kind: LexicalRecordKind, plaintext: &[u8]) -> io::Result<Vec<u8>> {
        let sealed = self
            .cipher
            .seal(&self.binding.record(kind), plaintext)
            .map_err(cipher_error)?;
        if sealed.len() != plaintext.len() + SEALED_OVERHEAD {
            return Err(cipher_error(LexicalCipherError::MalformedEnvelope));
        }
        Ok(sealed)
    }

    fn open_record(
        &self,
        kind: LexicalRecordKind,
        sealed: &[u8],
        plaintext_len: usize,
    ) -> io::Result<Vec<u8>> {
        let plaintext = self
            .cipher
            .open(&self.binding.record(kind), sealed)
            .map_err(cipher_error)?;
        if plaintext.len() != plaintext_len {
            return Err(cipher_error(LexicalCipherError::MalformedEnvelope));
        }
        Ok(plaintext)
    }
}

fn chunk_record(index: usize, plaintext_len: usize) -> LexicalRecordKind {
    LexicalRecordKind::Chunk {
        index: index as u64,
        plaintext_len: plaintext_len as u32,
    }
}

fn cipher_error(error: LexicalCipherError) -> io::Error {
    let kind = match error {
        LexicalCipherError::Unavailable | LexicalCipherError::ScopeMismatch => {
            io::ErrorKind::PermissionDenied
        }
        LexicalCipherError::InvalidFilename => io::ErrorKind::InvalidInput,
        LexicalCipherError::MalformedEnvelope | LexicalCipherError::AuthenticationFailed => {
            io::ErrorKind::InvalidData
        }
        LexicalCipherError::SealFailed => io::ErrorKind::Other,
    };
    io::Error::new(kind, error)
}

fn invalid_extent() -> io::Error {
    invalid_data("invalid sealed lexical file extent")
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
