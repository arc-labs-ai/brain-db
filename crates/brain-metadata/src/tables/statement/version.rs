use brain_core::{MemoryId, StatementId, SubjectId};
use redb::{ReadableTable, WriteTransaction};
use rkyv::rancor::Error as ArchiveError;
use zeroize::{Zeroize, Zeroizing};

use super::{evidence_overflow_key, EvidenceOverflow, StatementMetadata, EVIDENCE_OVERFLOW_TABLE};
use crate::row_aad::{push_hex, SPACE_KEYED};
use crate::statement::resolve::currency_byte;
use crate::tables::entity_mention::{
    MentionKeyError, MentionSeal, RowAad, SubjectDataKeys, SubjectKeyState,
};
use crate::{
    RecordStamp, RowScope, VersionDisposition, VersionImage, VersionRow, VersionStoreError,
    VersionWriter,
};

/// A retained statement and its evidence as they were at one publication.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct StatementVersion {
    row: StatementMetadata,
    overflow: Option<EvidenceOverflow>,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct SealedStatementVersion {
    asserted_by: Option<[u8; 16]>,
    payload: MentionSeal,
}

#[derive(Debug, thiserror::Error)]
pub enum StatementVersionError {
    #[error("invalid statement version archive: {0}")]
    Archive(#[source] ArchiveError),
    #[error("statement version custody: {0}")]
    Key(#[from] MentionKeyError),
    #[error("statement version payload does not match its header")]
    Identity,
    #[error("statement version evidence overflow is missing")]
    MissingOverflow,
    #[error(transparent)]
    Version(#[from] VersionStoreError),
}

impl StatementVersion {
    pub fn open(
        image: &VersionImage<'_>,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Self, StatementVersionError> {
        let header = image.header();
        let id = header.id();
        let VersionRow::Statement(statement) = id.row() else {
            return Err(StatementVersionError::Identity);
        };
        let mut archive = rkyv::util::AlignedVec::<16>::with_capacity(image.payload().len());
        archive.extend_from_slice(image.payload());
        let stored = rkyv::from_bytes::<SealedStatementVersion, ArchiveError>(&archive)
            .map_err(StatementVersionError::Archive)?;
        let subject = stored.asserted_by.map(SubjectId::from_bytes);
        let aad = binding(id.scope(), statement, id.recorded_from(), subject);
        let plain = match (subject, &stored.payload) {
            (Some(subject), MentionSeal::Subject(sealed)) => {
                keys.open_subject_payload(subject, &aad, sealed)?
            }
            (None, MentionSeal::Space(sealed)) => keys.open_space_payload(&aad, sealed)?,
            _ => return Err(StatementVersionError::Identity),
        };
        archive.clear();
        archive.extend_from_slice(&plain);
        let decoded = rkyv::from_bytes::<Self, ArchiveError>(&archive);
        archive.as_mut_slice().zeroize();
        let version = decoded.map_err(StatementVersionError::Archive)?;
        if version.row.statement_id() != statement
            || version.row.scope() != id.scope()
            || version.row.asserted_by_bytes != stored.asserted_by
            || version.row.validity_interval() != header.validity()
            || disposition(&version.row) != header.disposition()
            || version.row.evidence_overflow_id_bytes
                != version.overflow.as_ref().map(|row| row.overflow_id_bytes)
        {
            return Err(StatementVersionError::Identity);
        }
        Ok(version)
    }

    #[must_use]
    pub const fn row(&self) -> &StatementMetadata {
        &self.row
    }

    #[must_use]
    pub const fn overflow(&self) -> Option<&EvidenceOverflow> {
        self.overflow.as_ref()
    }

    pub fn sources(&self) -> impl Iterator<Item = MemoryId> + '_ {
        self.row
            .evidence_inline
            .iter()
            .map(|entry| entry.memory_id_bytes)
            .chain(
                self.overflow
                    .iter()
                    .flat_map(|row| row.memory_ids.iter().copied()),
            )
            .map(MemoryId::from_be_bytes)
    }

    pub fn publish(
        txn: &WriteTransaction,
        writer: &mut VersionWriter<'_>,
        record: RecordStamp,
        row: StatementMetadata,
        keys: &dyn SubjectDataKeys,
    ) -> Result<(), StatementVersionError> {
        let subject = row.asserted_by_bytes.map(SubjectId::from_bytes);
        if subject.is_some_and(|subject| keys.subject_key_state(subject) == SubjectKeyState::Erased)
        {
            return Ok(());
        }
        let overflow = match row.evidence_overflow_id_bytes {
            Some(id) => Some(
                txn.open_table(EVIDENCE_OVERFLOW_TABLE)
                    .map_err(VersionStoreError::from)?
                    .get(evidence_overflow_key(row.scope(), id))
                    .map_err(VersionStoreError::from)?
                    .ok_or(StatementVersionError::MissingOverflow)?
                    .value(),
            ),
            None => None,
        };
        let scope = row.scope();
        let statement = row.statement_id();
        let valid = row.validity_interval();
        let disposition = disposition(&row);
        let asserted_by = row.asserted_by_bytes;
        let aad = binding(scope, statement, record, subject);
        let snapshot = Self { row, overflow };
        let plain = Zeroizing::new(
            rkyv::to_bytes::<ArchiveError>(&snapshot)
                .map_err(StatementVersionError::Archive)?
                .into_vec(),
        );
        let payload = match subject {
            Some(subject) => {
                MentionSeal::Subject(keys.seal_subject_payload(subject, &aad, &plain)?)
            }
            None => MentionSeal::Space(keys.seal_space_payload(&aad, &plain)?),
        };
        let sealed = rkyv::to_bytes::<ArchiveError>(&SealedStatementVersion {
            asserted_by,
            payload,
        })
        .map_err(StatementVersionError::Archive)?;
        let id = writer.put(
            record,
            VersionRow::Statement(statement),
            valid,
            disposition,
            &sealed,
        )?;
        crate::claim_version_postings::insert(txn, id, &snapshot.row, snapshot.sources())?;
        Ok(())
    }
}

fn disposition(row: &StatementMetadata) -> VersionDisposition {
    if row.is_tombstoned()
        || matches!(
            row.currency,
            currency_byte::VOIDED | currency_byte::RETRACTED
        )
    {
        // The tombstone reason byte is zero for a currency-only withdrawal.
        VersionDisposition::Tombstone {
            reason: row.tombstone_reason,
        }
    } else if let Some(by) = row.superseded_by_bytes {
        VersionDisposition::Superseded {
            by: VersionRow::Statement(StatementId::from_bytes(by)),
        }
    } else {
        VersionDisposition::Value
    }
}

fn binding(
    scope: RowScope,
    statement: StatementId,
    stamp: RecordStamp,
    subject: Option<SubjectId>,
) -> RowAad {
    use std::fmt::Write;

    let mut row = String::new();
    push_hex(&mut row, &scope.space_id_bytes);
    row.push(':');
    push_hex(&mut row, &statement.to_bytes());
    row.push(':');
    match subject {
        Some(subject) => push_hex(&mut row, &subject.to_bytes()),
        None => row.push_str(SPACE_KEYED),
    }
    let (lsn, ordinal) = stamp.wal_order();
    write!(&mut row, ":{lsn:x}:{ordinal:x}:{:x}", stamp.recorded_at())
        .expect("writing to a string is infallible");
    RowAad::new(
        scope.namespace_id.to_string(),
        row,
        "brain:statement-version",
    )
}
