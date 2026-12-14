//! An exact-space records generation holds one active assertion set per memory.

use brain_core::nodes::assertion::AssertionError;
use brain_core::nodes::assertion_derivation::{AssertionSetRows, StageState};
use brain_core::time::SpanError;
use brain_core::{MemoryId, NamespaceId, SubjectId};
use brain_crypto::SealedSecret;
use brain_storage::wal::payload::{
    decode_assertion_set_rows, encode_assertion_set_rows, AssertionSetCodecError,
    AssertionSetCodecLimits, MAX_DERIVATION_RECORD_BYTES,
};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};
use zeroize::Zeroizing;

use crate::tables::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys};

const ACTIVE_SETS: TableDefinition<[u8; 16], (u64, &[u8])> =
    TableDefinition::new("__space_assertion_sets");
const PURPOSE: &str = "brain:space-assertion-set";

#[derive(Debug, thiserror::Error)]
pub enum AssertionTableError {
    #[error("the assertion set does not belong to this namespace")]
    WrongScope,
    #[error("the assertion set requires its publication LSN")]
    MissingLsn,
    #[error("the stored assertion set belongs to a different memory")]
    WrongMemory,
    #[error("the stored assertion set exceeds the publication ceiling")]
    SetTooLarge,
    #[error("assertion set payload: {0}")]
    Codec(#[from] AssertionSetCodecError),
    #[error("assertion set seal encoding: {0}")]
    SealEncoding(#[from] rkyv::rancor::Error),
    #[error("assertion set key: {0}")]
    Key(#[from] MentionKeyError),
    #[error("assertion citation: {0}")]
    Assertion(#[from] AssertionError),
    #[error("detection receipt citation: {0}")]
    Finding(#[from] SpanError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
}

pub struct SpaceAssertionTable<'a> {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    keys: &'a dyn SubjectDataKeys,
    limits: AssertionSetCodecLimits,
}

impl<'a> SpaceAssertionTable<'a> {
    pub fn for_generation(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        keys: &'a dyn SubjectDataKeys,
    ) -> Self {
        Self::new(
            identity,
            namespace,
            keys,
            crate::space_derivation::ASSERTION_LIMITS,
        )
    }

    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        keys: &'a dyn SubjectDataKeys,
        limits: AssertionSetCodecLimits,
    ) -> Self {
        Self {
            identity,
            namespace,
            keys,
            limits,
        }
    }

    pub fn read(
        &self,
        txn: &ReadTransaction,
        memory: MemoryId,
        subject: Option<SubjectId>,
        text: &str,
    ) -> Result<Option<(Lsn, AssertionSetRows)>, AssertionTableError> {
        let key = self.active_key(memory)?;
        match txn.open_table(ACTIVE_SETS) {
            Ok(table) => table
                .get(key)?
                .map(|stored| self.decode(memory, subject, text, stored.value()))
                .transpose(),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn read_in_txn(
        &self,
        txn: &WriteTransaction,
        memory: MemoryId,
        subject: Option<SubjectId>,
        text: &str,
    ) -> Result<Option<(Lsn, AssertionSetRows)>, AssertionTableError> {
        let key = self.active_key(memory)?;
        let table = txn.open_table(ACTIVE_SETS)?;
        let stored = table.get(key)?;
        stored
            .map(|stored| self.decode(memory, subject, text, stored.value()))
            .transpose()
    }

    /// File the set alongside its projections after the owner has guarded publication.
    pub fn put(
        &self,
        txn: &WriteTransaction,
        rows: &AssertionSetRows,
        subject: Option<SubjectId>,
        lsn: Lsn,
    ) -> Result<(), AssertionTableError> {
        let memory = rows.key().memory_id();
        let key = self.active_key(memory)?;
        let aad = self.aad(memory, lsn)?;
        let plain = Zeroizing::new(encode_assertion_set_rows(rows, self.limits)?);
        let seal = match subject {
            Some(subject) => self.keys.seal_subject_payload(subject, &aad, &plain)?,
            None => self.keys.seal_space_payload(&aad, &plain)?,
        };
        let sealed = rkyv::to_bytes::<rkyv::rancor::Error>(&seal)?;
        check_stored_size(&sealed)?;
        txn.open_table(ACTIVE_SETS)?
            .insert(key, (lsn.raw(), sealed.as_slice()))?;
        Ok(())
    }

    pub fn remove(
        &self,
        txn: &WriteTransaction,
        memory: MemoryId,
    ) -> Result<(), AssertionTableError> {
        let key = self.active_key(memory)?;
        txn.open_table(ACTIVE_SETS)?.remove(key)?;
        Ok(())
    }

    fn active_key(&self, memory: MemoryId) -> Result<[u8; 16], AssertionTableError> {
        if self.namespace.is_system()
            || memory.namespace() != self.namespace
            || memory.reserved() != 0
        {
            return Err(AssertionTableError::WrongScope);
        }
        Ok(memory.to_be_bytes())
    }

    fn decode(
        &self,
        memory: MemoryId,
        subject: Option<SubjectId>,
        text: &str,
        (lsn, bytes): (u64, &[u8]),
    ) -> Result<(Lsn, AssertionSetRows), AssertionTableError> {
        check_stored_size(bytes)?;
        let lsn = Lsn(lsn);
        let aad = self.aad(memory, lsn)?;
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        aligned.extend_from_slice(bytes);
        let seal = rkyv::from_bytes::<SealedSecret, rkyv::rancor::Error>(&aligned)?;
        let plain = match subject {
            Some(subject) => self.keys.open_subject_payload(subject, &aad, &seal)?,
            None => self.keys.open_space_payload(&aad, &seal)?,
        };
        let rows = decode_assertion_set_rows(&plain, self.limits)?;
        if rows.key().memory_id() != memory {
            return Err(AssertionTableError::WrongMemory);
        }
        for assertion in rows.assertions() {
            assertion.validate_for_text(text)?;
        }
        if let StageState::Completed(findings) = rows.receipt().detect() {
            for finding in findings.as_slice() {
                finding.span.slice(text)?;
            }
        }
        Ok((lsn, rows))
    }

    fn aad(&self, memory: MemoryId, lsn: Lsn) -> Result<RowAad, AssertionTableError> {
        if lsn == Lsn::ZERO {
            return Err(AssertionTableError::MissingLsn);
        }
        let row = format!(
            "{}/{}/{:032x}/{}",
            self.identity.space().0,
            self.identity.generation(),
            memory.raw(),
            lsn.raw()
        );
        Ok(RowAad::new(
            self.identity.namespace().to_string(),
            row,
            PURPOSE,
        ))
    }
}

fn check_stored_size(bytes: &[u8]) -> Result<(), AssertionTableError> {
    if bytes.len() > MAX_DERIVATION_RECORD_BYTES {
        return Err(AssertionTableError::SetTooLarge);
    }
    Ok(())
}
