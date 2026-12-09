//! `__space_edit_receipts`: one row per committed edit request.
//!
//! Key: `namespace u32 | space id (16) | request id (16)`, so a space's
//! receipts are one contiguous range.
//! Value: `TAG | identity (48) | namespace u32 |
//! request id (16) | digest (32) | lsn u64 | at_unix_nanos u64 |
//! operation u8 | answer`.

use brain_core::{NamespaceId, RequestId, SpaceId};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::answer;
use super::{SpaceEdit, SpaceEditAnswer, SpaceEditCorruption, SpaceEditError, SpaceEditKind};

const RECEIPTS: TableDefinition<[u8; KEY_LEN], &[u8]> =
    TableDefinition::new("__space_edit_receipts");
const KEY_LEN: usize = 4 + 16 + 16;
const TAG: [u8; 4] = *b"BEDT";
const HEADER_LEN: usize = 4 + 48 + 4 + 16 + 32 + 8 + 8 + 1;
/// The longest stored answer: an entity merge.
const ANSWER_MAX_LEN: usize = 1 + 3 * 16 + 3 * 4;

/// Durable binding between an edit request and what it answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceEditReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    lsn: Lsn,
    at_unix_nanos: u64,
    kind: SpaceEditKind,
    answer: SpaceEditAnswer,
}

impl SpaceEditReceipt {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    #[must_use]
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
    #[must_use]
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }
    #[must_use]
    pub fn request_digest(&self) -> [u8; 32] {
        self.request_digest
    }
    /// The LSN of the record that first committed the edit.
    #[must_use]
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }
    /// The instant the edit that first committed was stamped with.
    #[must_use]
    pub fn at_unix_nanos(&self) -> u64 {
        self.at_unix_nanos
    }
    #[must_use]
    pub fn kind(&self) -> SpaceEditKind {
        self.kind
    }
    #[must_use]
    pub fn answer(&self) -> SpaceEditAnswer {
        self.answer
    }
}

/// Reads an edit receipt only when its owner and request key match the
/// supplied identity.
pub fn read_space_edit_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<Option<SpaceEditReceipt>, SpaceEditError> {
    let table = txn.open_table(RECEIPTS)?;
    let row = table.get(key(namespace, identity.space(), request_id))?;
    row.map(|row| decode(row.value(), identity, namespace, request_id))
        .transpose()
}

/// Creates the receipt table, so a read transaction finds it on a store no
/// edit has reached yet.
pub fn materialize_space_edit_receipts(txn: &WriteTransaction) -> Result<(), redb::TableError> {
    txn.open_table(RECEIPTS)?;
    Ok(())
}

/// The stored receipt when `edit`'s request id is already on record with the
/// same digest and operation; any other content under that id is corruption.
pub fn repeat_of(
    txn: &WriteTransaction,
    edit: &SpaceEdit,
) -> Result<Option<SpaceEditReceipt>, SpaceEditError> {
    let origin = &edit.origin;
    let table = txn.open_table(RECEIPTS)?;
    let Some(row) = table.get(key(
        origin.namespace,
        origin.identity.space(),
        origin.request_id,
    ))?
    else {
        return Ok(None);
    };
    let receipt = decode(
        row.value(),
        origin.identity,
        origin.namespace,
        origin.request_id,
    )?;
    if receipt.request_digest != origin.request_digest || receipt.kind != edit.op.kind() {
        return Err(SpaceEditCorruption::ConflictingRepeat.into());
    }
    Ok(Some(receipt))
}

/// Records that `edit` committed at `lsn` with `answer`, stamped with the
/// edit's own instant.
pub fn write(
    txn: &WriteTransaction,
    edit: &SpaceEdit,
    lsn: Lsn,
    answer: &SpaceEditAnswer,
) -> Result<(), SpaceEditError> {
    let origin = &edit.origin;
    let mut bytes = Vec::with_capacity(HEADER_LEN + ANSWER_MAX_LEN);
    bytes.extend_from_slice(&TAG);
    bytes.extend_from_slice(origin.identity.namespace().as_bytes());
    bytes.extend_from_slice(origin.identity.space().0.as_bytes());
    bytes.extend_from_slice(origin.identity.generation().as_bytes());
    bytes.extend_from_slice(&origin.namespace.raw().to_be_bytes());
    bytes.extend_from_slice(&<[u8; 16]>::from(origin.request_id));
    bytes.extend_from_slice(&origin.request_digest);
    bytes.extend_from_slice(&lsn.raw().to_be_bytes());
    bytes.extend_from_slice(&origin.at_unix_nanos.to_be_bytes());
    bytes.push(edit.op.kind().as_u8());
    answer::encode(answer, &mut bytes);
    let mut table = txn.open_table(RECEIPTS)?;
    table.insert(
        key(origin.namespace, origin.identity.space(), origin.request_id),
        bytes.as_slice(),
    )?;
    Ok(())
}

fn key(namespace: NamespaceId, space: SpaceId, request_id: RequestId) -> [u8; KEY_LEN] {
    let mut key = [0u8; KEY_LEN];
    key[..4].copy_from_slice(&namespace.raw().to_be_bytes());
    key[4..20].copy_from_slice(space.0.as_bytes());
    key[20..].copy_from_slice(&<[u8; 16]>::from(request_id));
    key
}

fn decode(
    bytes: &[u8],
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<SpaceEditReceipt, SpaceEditError> {
    let encoding = SpaceEditCorruption::ReceiptEncoding;
    let Some((header, body)) = bytes.split_first_chunk::<HEADER_LEN>() else {
        return Err(encoding.into());
    };
    if header[..4] != TAG {
        return Err(encoding.into());
    }
    let field = |range: std::ops::Range<usize>| &header[range];
    let uuid =
        |range| uuid::Uuid::from_bytes(field(range).try_into().expect("fixed receipt range"));
    let owner = SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes(
            field(4..20).try_into().expect("fixed receipt range"),
        ),
        brain_core::SpaceId(uuid(20..36)),
        uuid(36..52),
    )
    .map_err(|_| encoding)?;
    let stored_namespace = NamespaceId::from(u32::from_be_bytes(
        field(52..56).try_into().expect("fixed receipt range"),
    ));
    if owner != identity || stored_namespace != namespace {
        return Err(SpaceEditCorruption::WrongOwner.into());
    }
    if field(56..72) != <[u8; 16]>::from(request_id).as_slice() {
        return Err(SpaceEditCorruption::RequestKeyMismatch.into());
    }
    let request_digest: [u8; 32] = field(72..104).try_into().expect("fixed receipt range");
    let lsn = Lsn(u64::from_be_bytes(
        field(104..112).try_into().expect("fixed receipt range"),
    ));
    let at_unix_nanos =
        u64::from_be_bytes(field(112..120).try_into().expect("fixed receipt range"));
    let kind = SpaceEditKind::from_u8(header[120]).ok_or(encoding)?;
    let answer = answer::decode(body).ok_or(encoding)?;
    if lsn.raw() == 0 || request_digest == [0; 32] || !answers(kind, &answer) {
        return Err(encoding.into());
    }
    Ok(SpaceEditReceipt {
        identity: owner,
        namespace: stored_namespace,
        request_id,
        request_digest,
        lsn,
        at_unix_nanos,
        kind,
        answer,
    })
}

/// Whether `answer` is one an edit of `kind` gives.
fn answers(kind: SpaceEditKind, answer: &SpaceEditAnswer) -> bool {
    use SpaceEditAnswer as A;
    match kind {
        SpaceEditKind::Supersede => matches!(answer, A::Superseded { .. }),
        SpaceEditKind::Tombstone => {
            matches!(answer, A::Tombstoned { .. } | A::AlreadyWithdrawn { .. })
        }
        SpaceEditKind::Retract => {
            matches!(answer, A::Retracted { .. } | A::AlreadyWithdrawn { .. })
        }
        SpaceEditKind::Void => matches!(answer, A::Voided { .. } | A::AlreadyVoided { .. }),
        SpaceEditKind::ResolveConflict => matches!(answer, A::ConflictResolved { .. }),
        SpaceEditKind::Retier => matches!(answer, A::Retiered { .. } | A::AlreadyAtTier { .. }),
        SpaceEditKind::EntityUpdate => matches!(answer, A::EntityUpdated { .. }),
        SpaceEditKind::EntityRename => matches!(answer, A::EntityRenamed { .. }),
        SpaceEditKind::EntityMerge => matches!(answer, A::EntityMerged { .. }),
        SpaceEditKind::EntityUnmerge => matches!(answer, A::EntityUnmerged { .. }),
        SpaceEditKind::EntityTombstone => matches!(
            answer,
            A::EntityTombstoned { .. } | A::EntityAlreadyTombstoned { .. }
        ),
        SpaceEditKind::RelationSupersede => matches!(answer, A::RelationSuperseded { .. }),
        SpaceEditKind::RelationTombstone => matches!(
            answer,
            A::RelationTombstoned { .. } | A::RelationAlreadyTombstoned { .. }
        ),
    }
}
