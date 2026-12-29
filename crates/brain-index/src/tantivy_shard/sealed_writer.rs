use std::fs::File;
use std::io::{self, Write};
use std::sync::Arc;

use tantivy::directory::{AntiCallToken, TerminatingWrite};

use super::sealed_file::{SealedFraming, CHUNK_LEN};
use crate::{LexicalCipher, LexicalFileBinding};

pub struct SealedWriter {
    stream: Option<SealedStream>,
}

impl SealedWriter {
    /// The directory supplies a newly created ciphertext file at offset zero.
    pub fn new(
        mut file: File,
        binding: LexicalFileBinding,
        cipher: Arc<dyn LexicalCipher>,
    ) -> io::Result<Self> {
        let framing = SealedFraming::write_header(&mut file, binding, cipher)?;
        Ok(Self {
            stream: Some(SealedStream {
                file,
                framing,
                pending: Vec::new(),
                written_plaintext_len: 0,
            }),
        })
    }
}

impl Write for SealedWriter {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        let result = self.stream.as_mut().ok_or_else(closed_writer)?.write(input);
        if result.is_err() {
            self.stream = None;
        }
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        // A partial chunk is emitted only at termination.
        self.stream.as_ref().map(|_| ()).ok_or_else(closed_writer)
    }
}

impl TerminatingWrite for SealedWriter {
    fn terminate_ref(&mut self, _: AntiCallToken) -> io::Result<()> {
        self.stream.take().ok_or_else(closed_writer)?.finish()
    }
}

struct SealedStream {
    file: File,
    framing: SealedFraming,
    pending: Vec<u8>,
    written_plaintext_len: usize,
}

impl SealedStream {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        let len = input.len().min(CHUNK_LEN - self.pending.len());
        if len == CHUNK_LEN {
            self.write_chunk(&input[..len])?;
        } else if len != 0 {
            if self.pending.capacity() == 0 {
                self.pending
                    .try_reserve_exact(CHUNK_LEN)
                    .map_err(io::Error::other)?;
            }
            self.pending.extend_from_slice(&input[..len]);
            if self.pending.len() == CHUNK_LEN {
                let mut pending = std::mem::take(&mut self.pending);
                self.write_chunk(&pending)?;
                pending.clear();
                self.pending = pending;
            }
        }
        Ok(len)
    }

    fn write_chunk(&mut self, plaintext: &[u8]) -> io::Result<()> {
        let next_len = self
            .written_plaintext_len
            .checked_add(plaintext.len())
            .ok_or_else(|| io::Error::other("sealed lexical plaintext length overflow"))?;
        let index = self.written_plaintext_len / CHUNK_LEN;
        let sealed = self.framing.seal_chunk(index, plaintext)?;
        self.file.write_all(&sealed)?;
        self.written_plaintext_len = next_len;
        Ok(())
    }

    fn finish(mut self) -> io::Result<()> {
        let pending = std::mem::take(&mut self.pending);
        if !pending.is_empty() {
            self.write_chunk(&pending)?;
        }
        let (eof, eof_offset) = self.framing.seal_eof(self.written_plaintext_len)?;
        let result = self
            .file
            .write_all(&eof)
            .and_then(|()| self.file.sync_all());
        if result.is_err() && self.file.set_len(eof_offset).is_ok() {
            let _ = self.file.sync_all();
        }
        result
    }
}

fn closed_writer() -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, "sealed lexical writer is closed")
}
