use std::path::{Path, PathBuf};

use crate::tantivy_shard::LexicalScope;

/// The physical owner authenticated by a generation-scoped cipher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LexicalGenerationIdentity {
    namespace: [u8; 16],
    space: [u8; 16],
    generation: [u8; 16],
}

impl LexicalGenerationIdentity {
    /// The admission adapter supplies the bytes of its checked physical owner.
    pub fn new(
        namespace: [u8; 16],
        space: [u8; 16],
        generation: [u8; 16],
    ) -> Result<Self, LexicalCipherError> {
        if [namespace, space, generation].contains(&[0; 16]) {
            return Err(LexicalCipherError::ScopeMismatch);
        }
        Ok(Self {
            namespace,
            space,
            generation,
        })
    }

    #[must_use]
    pub const fn namespace(&self) -> &[u8; 16] {
        &self.namespace
    }

    #[must_use]
    pub const fn space(&self) -> &[u8; 16] {
        &self.space
    }

    #[must_use]
    pub const fn generation(&self) -> &[u8; 16] {
        &self.generation
    }
}

/// One logical filename and rewrite in an admitted lexical index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalFileBinding {
    identity: LexicalGenerationIdentity,
    scope: LexicalScope,
    filename: PathBuf,
    format_version: u16,
    file_id: [u8; 16],
}

impl LexicalFileBinding {
    /// The filename is one canonical component relative to the index directory.
    pub fn new(
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
        filename: &Path,
        format_version: u16,
        file_id: [u8; 16],
    ) -> Result<Self, LexicalCipherError> {
        let name = filename.as_os_str();
        if filename.file_name() != Some(name) || name.as_encoded_bytes().contains(&0) {
            return Err(LexicalCipherError::InvalidFilename);
        }
        Ok(Self {
            identity,
            scope,
            filename: filename.to_path_buf(),
            format_version,
            file_id,
        })
    }

    #[must_use]
    pub const fn identity(&self) -> LexicalGenerationIdentity {
        self.identity
    }

    #[must_use]
    pub const fn scope(&self) -> LexicalScope {
        self.scope
    }

    #[must_use]
    pub fn filename(&self) -> &Path {
        &self.filename
    }

    #[must_use]
    pub fn filename_bytes(&self) -> &[u8] {
        self.filename.as_os_str().as_encoded_bytes()
    }

    #[must_use]
    pub const fn format_version(&self) -> u16 {
        self.format_version
    }

    #[must_use]
    pub const fn file_id(&self) -> [u8; 16] {
        self.file_id
    }

    /// Supply the file ID from the header or the fresh ID for a rewrite.
    #[must_use]
    pub fn with_file_id(self, file_id: [u8; 16]) -> Self {
        Self { file_id, ..self }
    }

    /// Refuse a record presented to a cipher for a different generation or scope.
    pub fn check_scope(
        &self,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<(), LexicalCipherError> {
        if self.identity != identity || self.scope != scope {
            return Err(LexicalCipherError::ScopeMismatch);
        }
        Ok(())
    }

    #[must_use]
    pub const fn record(&self, kind: LexicalRecordKind) -> LexicalFileRecord<'_> {
        LexicalFileRecord {
            binding: self,
            kind,
        }
    }
}

/// The authenticated position and extent of a sealed lexical record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexicalRecordKind {
    Header,
    Chunk {
        index: u64,
        plaintext_len: u32,
    },
    Eof {
        total_plaintext_len: u64,
        chunk_count: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LexicalFileRecord<'a> {
    binding: &'a LexicalFileBinding,
    kind: LexicalRecordKind,
}

impl<'a> LexicalFileRecord<'a> {
    #[must_use]
    pub const fn binding(&self) -> &'a LexicalFileBinding {
        self.binding
    }

    #[must_use]
    pub const fn kind(&self) -> LexicalRecordKind {
        self.kind
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LexicalCipherError {
    #[error("owning lexical key unavailable")]
    Unavailable,
    #[error("lexical cipher owner or index scope does not match")]
    ScopeMismatch,
    #[error("invalid lexical filename")]
    InvalidFilename,
    #[error("malformed lexical cipher envelope")]
    MalformedEnvelope,
    #[error("lexical record authentication failed")]
    AuthenticationFailed,
    #[error("lexical record sealing failed")]
    SealFailed,
}

/// A cipher admitted for one physical generation and one index scope.
/// Seal and open require the record's binding to match both.
pub trait LexicalCipher: Send + Sync {
    fn identity(&self) -> LexicalGenerationIdentity;

    fn scope(&self) -> LexicalScope;

    /// The key ID, nonce and AEAD tag add 32 bytes to every sealed record.
    fn sealed_overhead(&self) -> usize {
        32
    }

    /// Generate an independent random file identifier for each rewrite.
    fn new_file_id(&self) -> Result<[u8; 16], LexicalCipherError>;

    /// Seal as a big-endian 4-byte key ID, a 12-byte nonce and tagged ciphertext.
    fn seal(
        &self,
        record: &LexicalFileRecord<'_>,
        plaintext: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError>;

    /// Refuse malformed envelopes. A wrong key and an invalid tag both yield
    /// [`LexicalCipherError::AuthenticationFailed`].
    fn open(
        &self,
        record: &LexicalFileRecord<'_>,
        sealed: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError>;
}
