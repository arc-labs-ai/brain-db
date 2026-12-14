//! `__space_schema_receipts`: one row per committed schema request.
//!
//! Key: `namespace u32 | space id (16) | request id (16)`, so a space's
//! receipts are one contiguous range and a purge erases them by that range.
//! Value: `TAG | identity (48) | namespace u32 | request id (16) |
//! digest (32) | lsn u64 | mode u8 | version u32 | effective epoch u64 |
//! schema generation id (32)`.

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::{NamespaceId, RequestId, SpaceId};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::{
    SpaceSchemaCorruption, SpaceSchemaError, SpaceSchemaModeKind, SpaceSchemaOrigin,
    SpaceSchemaRequest,
};

pub const RECEIPTS: TableDefinition<[u8; KEY_LEN], &[u8]> =
    TableDefinition::new("__space_schema_receipts");
const KEY_LEN: usize = 4 + 16 + 16;
const TAG: [u8; 4] = *b"BSSR";
const LEN: usize = 4 + 48 + 4 + 16 + 32 + 8 + 1 + 4 + 8 + 32;

/// The administrative version and effective schema that a request committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceSchemaReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    lsn: Lsn,
    mode: SpaceSchemaModeKind,
    version: u32,
    effective_epoch: u64,
    schema_generation_id: SchemaGenerationId,
}

impl SpaceSchemaReceipt {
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
    /// The LSN of the record that first committed the request.
    #[must_use]
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }
    #[must_use]
    pub fn mode(&self) -> SpaceSchemaModeKind {
        self.mode
    }
    /// The schema version the request created.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }
    #[must_use]
    pub fn effective_epoch(&self) -> u64 {
        self.effective_epoch
    }
    #[must_use]
    pub fn schema_generation_id(&self) -> SchemaGenerationId {
        self.schema_generation_id
    }
}

/// Reads a schema receipt only when its owner and request key match the
/// supplied identity.
pub fn read_space_schema_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<Option<SpaceSchemaReceipt>, SpaceSchemaError> {
    let table = txn.open_table(RECEIPTS)?;
    let row = table.get(key(namespace, identity.space(), request_id))?;
    row.map(|row| decode(row.value(), identity, namespace, request_id))
        .transpose()
}

/// The original receipt for a request repeated with the same digest and mode.
/// A request id repeated with different content is corruption.
pub fn repeat_version(
    txn: &WriteTransaction,
    request: &SpaceSchemaRequest,
) -> Result<Option<SpaceSchemaReceipt>, SpaceSchemaError> {
    let origin = &request.origin;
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
    if receipt.request_digest != origin.request_digest || receipt.mode != request.mode.kind() {
        return Err(SpaceSchemaCorruption::ConflictingRepeat.into());
    }
    Ok(Some(receipt))
}

/// Records the administrative version and effective schema at commit.
pub fn write(
    txn: &WriteTransaction,
    request: &SpaceSchemaRequest,
    lsn: Lsn,
    version: u32,
    effective_epoch: u64,
    schema_generation_id: SchemaGenerationId,
) -> Result<(), SpaceSchemaError> {
    let origin: &SpaceSchemaOrigin = &request.origin;
    let mut bytes = Vec::with_capacity(LEN);
    bytes.extend_from_slice(&TAG);
    bytes.extend_from_slice(origin.identity.namespace().as_bytes());
    bytes.extend_from_slice(origin.identity.space().0.as_bytes());
    bytes.extend_from_slice(origin.identity.generation().as_bytes());
    bytes.extend_from_slice(&origin.namespace.raw().to_be_bytes());
    bytes.extend_from_slice(&<[u8; 16]>::from(origin.request_id));
    bytes.extend_from_slice(&origin.request_digest);
    bytes.extend_from_slice(&lsn.raw().to_be_bytes());
    bytes.push(request.mode.kind().as_u8());
    bytes.extend_from_slice(&version.to_be_bytes());
    bytes.extend_from_slice(&effective_epoch.to_be_bytes());
    bytes.extend_from_slice(schema_generation_id.as_bytes());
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
) -> Result<SpaceSchemaReceipt, SpaceSchemaError> {
    let encoding = SpaceSchemaCorruption::ReceiptEncoding;
    let Ok(row) = <&[u8; LEN]>::try_from(bytes) else {
        return Err(encoding.into());
    };
    if row[..4] != TAG {
        return Err(encoding.into());
    }
    let field = |range: std::ops::Range<usize>| &row[range];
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
        return Err(SpaceSchemaCorruption::WrongOwner.into());
    }
    if field(56..72) != <[u8; 16]>::from(request_id).as_slice() {
        return Err(SpaceSchemaCorruption::RequestKeyMismatch.into());
    }
    let request_digest: [u8; 32] = field(72..104).try_into().expect("fixed receipt range");
    let lsn = Lsn(u64::from_be_bytes(
        field(104..112).try_into().expect("fixed receipt range"),
    ));
    let mode = SpaceSchemaModeKind::from_u8(row[112]).ok_or(encoding)?;
    let version = u32::from_be_bytes(field(113..117).try_into().expect("fixed receipt range"));
    if lsn.raw() == 0 || request_digest == [0; 32] || version == 0 {
        return Err(encoding.into());
    }
    let effective_epoch =
        u64::from_be_bytes(field(117..125).try_into().expect("fixed receipt range"));
    let schema_generation_id =
        SchemaGenerationId::from_bytes(field(125..157).try_into().expect("fixed receipt range"));
    Ok(SpaceSchemaReceipt {
        identity: owner,
        namespace: stored_namespace,
        request_id,
        request_digest,
        lsn,
        mode,
        version,
        effective_epoch,
        schema_generation_id,
    })
}
