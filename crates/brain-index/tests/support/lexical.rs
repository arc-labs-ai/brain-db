use std::path::PathBuf;
use std::sync::Arc;

use super::brain_index::tantivy_shard::KeyedLexicalDirectory;
use super::brain_index::{
    LexicalCipher, LexicalCipherError, LexicalDirs, LexicalFileRecord, LexicalGenerationIdentity,
    LexicalOpenError, LexicalRecordKind, LexicalScope, SpaceAddress,
};
use brain_crypto::sealed::{
    generate_lexical_file_id, DerivedLexicalFile, DerivedLexicalRecord, DerivedLexicalScope,
};
use brain_crypto::{Binding, KeyRing, SealedSecret};

#[derive(Debug)]
pub struct TestDirs {
    pub root: PathBuf,
}

impl TestDirs {
    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
}

impl LexicalDirs for TestDirs {
    fn dir(&self, space: SpaceAddress, scope: LexicalScope) -> Result<PathBuf, LexicalOpenError> {
        let leaf = match scope {
            LexicalScope::MemoryText => "memory-text",
            LexicalScope::StatementText => "statement-text",
        };
        Ok(self
            .root
            .join(space.namespace().raw().to_string())
            .join(space.space().0.to_string())
            .join(leaf))
    }

    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<LexicalGenerationIdentity>, LexicalOpenError> {
        let mut namespace = [1; 16];
        namespace[..4].copy_from_slice(&space.namespace().raw().to_be_bytes());
        Ok(Some(
            LexicalGenerationIdentity::new(namespace, *space.space().0.as_bytes(), [2; 16])
                .expect("fixture generation"),
        ))
    }

    fn admit(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<KeyedLexicalDirectory, LexicalOpenError> {
        let path = self.dir(space, scope)?;
        admission(
            path,
            space,
            scope,
            self.generation(space)?.expect("fixture generation"),
            identity,
        )
    }
}

pub fn admission(
    path: PathBuf,
    space: SpaceAddress,
    scope: LexicalScope,
    owner: LexicalGenerationIdentity,
    requested: LexicalGenerationIdentity,
) -> Result<KeyedLexicalDirectory, LexicalOpenError> {
    let key = blake3::hash(
        &[
            owner.namespace().as_slice(),
            owner.space().as_slice(),
            owner.generation().as_slice(),
        ]
        .concat(),
    );
    let keys = KeyRing::new(1, key.as_bytes()).expect("fixture key");
    KeyedLexicalDirectory::new(
        path,
        space,
        requested,
        scope,
        Arc::new(FixtureCipher {
            identity: owner,
            scope,
            keys,
        }),
    )
}

struct FixtureCipher {
    identity: LexicalGenerationIdentity,
    scope: LexicalScope,
    keys: KeyRing,
}

impl FixtureCipher {
    fn binding<'a>(
        &'a self,
        record: &'a LexicalFileRecord<'_>,
    ) -> Result<Binding<'a>, LexicalCipherError> {
        let file = record.binding();
        file.check_scope(self.identity, self.scope)?;
        let scope = match self.scope {
            LexicalScope::MemoryText => DerivedLexicalScope::MemoryText,
            LexicalScope::StatementText => DerivedLexicalScope::StatementText,
        };
        let file = DerivedLexicalFile::new(
            file.format_version(),
            scope,
            file.filename_bytes(),
            file.file_id(),
        );
        let record = match record.kind() {
            LexicalRecordKind::Header => DerivedLexicalRecord::Header,
            LexicalRecordKind::Chunk {
                index,
                plaintext_len,
            } => DerivedLexicalRecord::Chunk {
                index,
                plaintext_len,
            },
            LexicalRecordKind::Eof {
                total_plaintext_len,
                chunk_count,
            } => DerivedLexicalRecord::Eof {
                total_plaintext_len,
                chunk_count,
            },
        };
        Ok(Binding::derived_lexical(
            self.identity.namespace(),
            self.identity.space(),
            self.identity.generation(),
            file,
            record,
        ))
    }
}

impl LexicalCipher for FixtureCipher {
    fn identity(&self) -> LexicalGenerationIdentity {
        self.identity
    }

    fn scope(&self) -> LexicalScope {
        self.scope
    }

    fn new_file_id(&self) -> Result<[u8; 16], LexicalCipherError> {
        generate_lexical_file_id().map_err(|_| LexicalCipherError::SealFailed)
    }

    fn seal(
        &self,
        record: &LexicalFileRecord<'_>,
        plaintext: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError> {
        let sealed = self
            .keys
            .seal(plaintext, self.binding(record)?)
            .map_err(|_| LexicalCipherError::SealFailed)?;
        let mut bytes = Vec::with_capacity(16 + sealed.ciphertext.len());
        bytes.extend_from_slice(&sealed.kek_id.to_be_bytes());
        bytes.extend_from_slice(&sealed.nonce);
        bytes.extend_from_slice(&sealed.ciphertext);
        Ok(bytes)
    }

    fn open(
        &self,
        record: &LexicalFileRecord<'_>,
        sealed: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError> {
        if sealed.len() < self.sealed_overhead() {
            return Err(LexicalCipherError::MalformedEnvelope);
        }
        let envelope = SealedSecret {
            kek_id: u32::from_be_bytes(sealed[..4].try_into().expect("key id")),
            nonce: sealed[4..16].try_into().expect("nonce"),
            ciphertext: sealed[16..].to_vec(),
        };
        self.keys
            .open(&envelope, self.binding(record)?)
            .map(|plaintext| plaintext.to_vec())
            .map_err(|_| LexicalCipherError::AuthenticationFailed)
    }
}
