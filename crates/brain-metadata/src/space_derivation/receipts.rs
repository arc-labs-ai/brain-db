use std::collections::{HashMap, HashSet};

use brain_core::nodes::EventId;
use brain_core::{EntityId, MemoryId, RelationId, StatementId, SubjectId};
use brain_storage::{wal::Lsn, SpaceIdentity};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{
    open_source_row, read_space_derivation_receipt, scoped_live_source, seal_source_row,
    DerivationOrigin, SpaceDerivationCorruption, SpaceDerivationError, SpaceDerivationInvalid,
    SpaceDerivationReceipt,
};
use crate::tables::{entity_mention::SubjectDataKeys, scope::RowScope};

pub const MAX_DERIVATION_CANDIDATES: usize = 512;

type ReceiptKey = (u32, [u8; 16], [u8; 16], [u8; 16], u64);
const RECEIPTS: TableDefinition<ReceiptKey, &[u8]> =
    TableDefinition::new("__space_extraction_candidate_receipts");
const RECEIPT_PURPOSE: &str = "brain:extraction-candidate-receipt";

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct DerivationCandidateKey {
    generation: Uuid,
    source: MemoryId,
    revision: u64,
    candidate: u32,
}

impl DerivationCandidateKey {
    pub fn new(generation: Uuid, source: MemoryId, revision: u64, candidate: u32) -> Self {
        Self {
            generation,
            source,
            revision,
            candidate,
        }
    }

    pub fn generation(self) -> Uuid {
        self.generation
    }

    pub fn source(self) -> MemoryId {
        self.source
    }

    pub fn revision(self) -> u64 {
        self.revision
    }

    pub fn candidate(self) -> u32 {
        self.candidate
    }

    pub fn stable_id(self) -> [u8; 16] {
        let mut hash = blake3::Hasher::new_derive_key("brain:derivation-candidate");
        hash.update(self.generation.as_bytes());
        hash.update(&self.source.to_be_bytes());
        hash.update(&self.revision.to_be_bytes());
        hash.update(&self.candidate.to_be_bytes());
        let mut id = [0; 16];
        hash.finalize_xof().fill(&mut id);
        id
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExtractionAttemptStatus {
    Complete,
    NoModelOutput,
    ProviderAbsent,
    Failed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExtractionOverflow {
    None,
    Counted(u64),
    Uncounted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExtractionDropStage {
    Parse,
    Resolve,
    Normalize,
    Dedup,
    Apply,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExtractionDropReason {
    InvalidShape,
    InvalidRole,
    InvalidQuote,
    QuoteAbsent,
    InvalidPrecision,
    InvalidQuestion,
    UnknownEntity,
    AmbiguousEntity,
    UnknownPredicate,
    InvalidValue,
    Duplicate,
    NotLive,
    Refused,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum ExtractionTarget {
    Entity(EntityId),
    Fact(StatementId),
    Relation(RelationId),
    Event(EventId),
    Document(StatementId),
    Occurrence(u32),
    Retraction(u16),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExtractionCandidateDisposition {
    Applied(ExtractionTarget),
    Dropped {
        stage: ExtractionDropStage,
        reason: ExtractionDropReason,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExtractionCandidateProposal {
    Apply(ExtractionTarget),
    Dropped {
        stage: ExtractionDropStage,
        reason: ExtractionDropReason,
    },
}

/// All admitted candidates and prior dispositions for one extraction attempt.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExtractionAttempt {
    revision: u64,
    status: ExtractionAttemptStatus,
    overflow: ExtractionOverflow,
    candidates: Vec<(DerivationCandidateKey, ExtractionCandidateProposal)>,
}

impl ExtractionAttempt {
    pub fn new(
        revision: u64,
        status: ExtractionAttemptStatus,
        overflow: ExtractionOverflow,
        mut candidates: Vec<(DerivationCandidateKey, ExtractionCandidateProposal)>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        candidates.sort_unstable_by_key(|(key, _)| *key);
        let attempt = Self {
            revision,
            status,
            overflow,
            candidates,
        };
        attempt.validate()?;
        Ok(attempt)
    }

    pub fn status(&self) -> ExtractionAttemptStatus {
        self.status
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn validate(&self) -> Result<(), SpaceDerivationInvalid> {
        if self.candidates.len() > MAX_DERIVATION_CANDIDATES {
            return Err(SpaceDerivationInvalid::TooMany {
                what: "extraction candidates",
                limit: MAX_DERIVATION_CANDIDATES,
            });
        }
        let invalid_status = matches!(
            self.status,
            ExtractionAttemptStatus::ProviderAbsent | ExtractionAttemptStatus::NoModelOutput
        ) && (!self.candidates.is_empty()
            || self.overflow != ExtractionOverflow::None);
        if invalid_status || self.overflow == ExtractionOverflow::Counted(0) {
            return Err(SpaceDerivationInvalid::CandidateSet);
        }
        let mut proposed = HashSet::new();
        for (key, proposal) in &self.candidates {
            if key.revision() != self.revision {
                return Err(SpaceDerivationInvalid::CandidateSet);
            }
            match proposal {
                ExtractionCandidateProposal::Apply(target)
                    if self.status != ExtractionAttemptStatus::Complete
                        || !proposed.insert(target) =>
                {
                    return Err(SpaceDerivationInvalid::CandidateSet);
                }
                ExtractionCandidateProposal::Dropped {
                    stage: ExtractionDropStage::Apply,
                    ..
                } if self.status != ExtractionAttemptStatus::Failed => {
                    return Err(SpaceDerivationInvalid::CandidateSet);
                }
                _ => {}
            }
        }
        if self
            .candidates
            .windows(2)
            .any(|pair| pair[0].0 >= pair[1].0)
        {
            return Err(SpaceDerivationInvalid::CandidateSet);
        }
        Ok(())
    }

    pub fn candidates(&self) -> &[(DerivationCandidateKey, ExtractionCandidateProposal)] {
        &self.candidates
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExtractionReceipt {
    revision: u64,
    operation_lsn: u64,
    operation_digest: [u8; 32],
    status: ExtractionAttemptStatus,
    overflow: ExtractionOverflow,
    candidates: Vec<(DerivationCandidateKey, ExtractionCandidateDisposition)>,
}

impl ExtractionReceipt {
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn operation_lsn(&self) -> Lsn {
        Lsn(self.operation_lsn)
    }

    pub fn status(&self) -> ExtractionAttemptStatus {
        self.status
    }

    pub fn overflow(&self) -> ExtractionOverflow {
        self.overflow
    }

    pub fn candidates(&self) -> &[(DerivationCandidateKey, ExtractionCandidateDisposition)] {
        &self.candidates
    }
}

fn key(scope: RowScope, identity: SpaceIdentity, source: MemoryId, revision: u64) -> ReceiptKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        *identity.generation().as_bytes(),
        source.to_be_bytes(),
        revision,
    )
}

pub fn publish_receipt(
    txn: &WriteTransaction,
    operation: SpaceDerivationReceipt,
    attempt: &ExtractionAttempt,
    applied: &HashMap<ExtractionTarget, ExtractionCandidateDisposition>,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<ExtractionReceipt, SpaceDerivationError> {
    let DerivationOrigin::Extraction { memory_id } = operation.origin() else {
        return Err(SpaceDerivationCorruption::WrongOwner.into());
    };
    let mut candidates = Vec::with_capacity(attempt.candidates.len());
    for &(key, proposal) in &attempt.candidates {
        let disposition = match proposal {
            ExtractionCandidateProposal::Apply(target) => *applied
                .get(&target)
                .ok_or(SpaceDerivationCorruption::BodyEncoding)?,
            ExtractionCandidateProposal::Dropped { stage, reason } => {
                ExtractionCandidateDisposition::Dropped { stage, reason }
            }
        };
        candidates.push((key, disposition));
    }
    let receipt = ExtractionReceipt {
        revision: attempt.revision,
        operation_lsn: operation.lsn().raw(),
        operation_digest: operation.body_digest,
        status: attempt.status,
        overflow: attempt.overflow,
        candidates,
    };
    let identity = operation.identity();
    let scope = RowScope::new(operation.namespace, identity.space());
    let row = key(scope, identity, memory_id, attempt.revision);
    let sealed = seal_source_row(
        identity,
        memory_id,
        &attempt.revision.to_be_bytes(),
        RECEIPT_PURPOSE,
        subject,
        keys,
        &receipt,
    )?;
    let mut table = txn.open_table(RECEIPTS)?;
    if table.get(row)?.is_some() {
        return Err(SpaceDerivationCorruption::ConflictingRepeat.into());
    }
    table.insert(row, sealed.as_slice())?;
    Ok(receipt)
}

/// Opens a specific receipt for an authorized live source in the pinned records view.
pub fn read_extraction_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    revision: u64,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<Option<ExtractionReceipt>, SpaceDerivationError> {
    read_receipt(txn, identity, scope, source, Some(revision), subject, keys)
}

/// Opens the receipt referenced by the source's extraction settlement.
pub fn read_source_extraction_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<Option<ExtractionReceipt>, SpaceDerivationError> {
    read_receipt(txn, identity, scope, source, None, subject, keys)
}

fn read_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    revision: Option<u64>,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<Option<ExtractionReceipt>, SpaceDerivationError> {
    if identity.space() != scope.space() || !scoped_live_source(txn, scope, source, subject)? {
        return Ok(None);
    }
    let Some(operation) = read_space_derivation_receipt(
        txn,
        identity,
        DerivationOrigin::Extraction { memory_id: source },
    )?
    else {
        return Ok(None);
    };
    if operation.namespace != scope.namespace() {
        return Err(SpaceDerivationCorruption::WrongOwner.into());
    }
    if revision.is_some() && operation.extraction_revision() != revision {
        return Ok(None);
    }
    let Some(revision) = operation.extraction_revision() else {
        return Ok(None);
    };
    let table = txn.open_table(RECEIPTS)?;
    let receipt = table.get(key(scope, identity, source, revision))?;
    receipt
        .map(|row| decode(operation, source, revision, subject, keys, row.value()))
        .transpose()
}

pub fn read_repeat_receipt(
    txn: &WriteTransaction,
    operation: SpaceDerivationReceipt,
    source: MemoryId,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<Option<ExtractionReceipt>, SpaceDerivationError> {
    let Some(revision) = operation.extraction_revision() else {
        return Ok(None);
    };
    let scope = RowScope::new(operation.namespace, operation.identity().space());
    let table = txn.open_table(RECEIPTS)?;
    let receipt = table.get(key(scope, operation.identity(), source, revision))?;
    receipt
        .map(|row| decode(operation, source, revision, subject, keys, row.value()))
        .transpose()
}

fn decode(
    operation: SpaceDerivationReceipt,
    source: MemoryId,
    revision: u64,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
    bytes: &[u8],
) -> Result<ExtractionReceipt, SpaceDerivationError> {
    let receipt: ExtractionReceipt = open_source_row(
        operation.identity(),
        source,
        &revision.to_be_bytes(),
        RECEIPT_PURPOSE,
        subject,
        keys,
        bytes,
    )?;
    if receipt.revision != revision
        || receipt.operation_lsn() != operation.lsn()
        || receipt.operation_digest != operation.body_digest
    {
        return Err(SpaceDerivationCorruption::ReceiptEncoding.into());
    }
    Ok(receipt)
}

pub fn erase_extraction_receipts(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
) -> Result<(), SpaceDerivationError> {
    if identity.space() != scope.space() || source.namespace() != scope.namespace() {
        return Ok(());
    }
    let mut table = txn.open_table(RECEIPTS)?;
    let range = key(scope, identity, source, 0)..=key(scope, identity, source, u64::MAX);
    for row in table.extract_if(range, |_, _| true)? {
        row?;
    }
    Ok(())
}
