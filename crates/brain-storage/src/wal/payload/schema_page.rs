use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity, SpaceLayoutError};

use super::super::record::Lsn;
use super::{is_tenant_memory, put_optional_memory, Reader, WalPayloadError};

/// Maximum number of selected memories stored in a durable schema page.
pub const MAX_SCHEMA_PAGE_ROWS: usize = 1_000;
const SOURCE_BYTES: usize = 16 + 8;
const MAX_HEADER_BYTES: usize = 48 + 4 + 32 + 16 + 8 + 2 * (1 + 16) + 4 + 4;
const REQUEST_DOMAIN: &[u8; 18] = b"brain.schema-page\0";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SchemaPageNext {
    After(MemoryId),
    Exhausted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SchemaPageSource {
    pub memory_id: MemoryId,
    pub source_revision: u64,
}

/// One bounded step of a scan pinned to an exact space, schema and write cutoff.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchemaPage {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    target: SchemaGenerationId,
    upper: MemoryId,
    cutoff_lsn: Lsn,
    expected_after: Option<MemoryId>,
    next: SchemaPageNext,
    examined: u32,
    selected: Vec<SchemaPageSource>,
}

impl SchemaPage {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        target: SchemaGenerationId,
        upper: MemoryId,
        cutoff_lsn: Lsn,
        expected_after: Option<MemoryId>,
        next: SchemaPageNext,
        examined: u32,
        selected: Vec<SchemaPageSource>,
        max_rows: usize,
    ) -> Result<Self, SchemaPageError> {
        check_counts(examined, selected.len(), max_rows)?;
        let in_scope = |id| is_tenant_memory(id) && id.namespace() == namespace;
        if !in_scope(upper) || expected_after.is_some_and(|id| !in_scope(id)) {
            return Err(SchemaPageError::Scope);
        }
        if cutoff_lsn == Lsn::ZERO {
            return Err(SchemaPageError::Cutoff);
        }
        if expected_after.is_some_and(|id| id > upper) {
            return Err(SchemaPageError::Cursor);
        }
        let through = match next {
            SchemaPageNext::After(id) => {
                if !in_scope(id) {
                    return Err(SchemaPageError::Scope);
                }
                if examined == 0 || Some(id) <= expected_after || id > upper {
                    return Err(SchemaPageError::Cursor);
                }
                id
            }
            SchemaPageNext::Exhausted => upper,
        };
        if expected_after == Some(upper) && examined != 0 {
            return Err(SchemaPageError::Cursor);
        }
        let mut previous = expected_after;
        for row in &selected {
            if !in_scope(row.memory_id) {
                return Err(SchemaPageError::Scope);
            }
            if Some(row.memory_id) <= previous || row.memory_id > through {
                return Err(SchemaPageError::SelectionOrder);
            }
            if row.source_revision == 0 {
                return Err(SchemaPageError::SourceRevision);
            }
            previous = Some(row.memory_id);
        }
        Ok(Self {
            identity,
            namespace,
            target,
            upper,
            cutoff_lsn,
            expected_after,
            next,
            examined,
            selected,
        })
    }

    pub const fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub const fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub const fn target(&self) -> SchemaGenerationId {
        self.target
    }

    pub const fn upper(&self) -> MemoryId {
        self.upper
    }

    pub const fn cutoff_lsn(&self) -> Lsn {
        self.cutoff_lsn
    }

    pub const fn expected_after(&self) -> Option<MemoryId> {
        self.expected_after
    }

    pub const fn next(&self) -> SchemaPageNext {
        self.next
    }

    pub const fn examined(&self) -> u32 {
        self.examined
    }

    pub fn selected(&self) -> &[SchemaPageSource] {
        &self.selected
    }

    /// A retry at the same cursor uses the same request ID. The transaction digest binds its contents.
    pub fn request_id(&self) -> RequestId {
        let mut name = [0; REQUEST_DOMAIN.len() + 16 + 16 + 32 + 1 + 16];
        let (domain, fields) = name.split_at_mut(REQUEST_DOMAIN.len());
        domain.copy_from_slice(REQUEST_DOMAIN);
        fields[..16].copy_from_slice(self.identity.namespace().as_bytes());
        fields[16..32].copy_from_slice(self.identity.generation().as_bytes());
        fields[32..64].copy_from_slice(self.target.as_bytes());
        if let Some(after) = self.expected_after {
            fields[64] = 1;
            fields[65..].copy_from_slice(&after.to_be_bytes());
        }
        RequestId(Uuid::new_v5(&self.identity.space().0, &name))
    }
}

pub fn encode_schema_page(page: &SchemaPage) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(MAX_HEADER_BYTES + SOURCE_BYTES * page.selected.len());
    bytes.extend_from_slice(page.identity.namespace().as_bytes());
    bytes.extend_from_slice(page.identity.space().0.as_bytes());
    bytes.extend_from_slice(page.identity.generation().as_bytes());
    bytes.extend_from_slice(&page.namespace.raw().to_le_bytes());
    bytes.extend_from_slice(page.target.as_bytes());
    bytes.extend_from_slice(&page.upper.to_be_bytes());
    bytes.extend_from_slice(&page.cutoff_lsn.raw().to_le_bytes());
    put_optional_memory(&mut bytes, page.expected_after);
    put_optional_memory(
        &mut bytes,
        match page.next {
            SchemaPageNext::After(id) => Some(id),
            SchemaPageNext::Exhausted => None,
        },
    );
    bytes.extend_from_slice(&page.examined.to_le_bytes());
    bytes.extend_from_slice(&(page.selected.len() as u32).to_le_bytes());
    for source in &page.selected {
        bytes.extend_from_slice(&source.memory_id.to_be_bytes());
        bytes.extend_from_slice(&source.source_revision.to_le_bytes());
    }
    bytes
}

/// Recovers pages within the durable format bound, independently of current scheduling capacity.
pub fn decode_schema_page(bytes: &[u8]) -> Result<SchemaPage, SchemaPageError> {
    let mut r = Reader::new(bytes);
    let identity = SpaceIdentity::new(
        NamespaceUuid::from_bytes(r.array16()?),
        SpaceId::from(r.array16()?),
        Uuid::from_bytes(r.array16()?),
    )
    .map_err(SchemaPageError::Identity)?;
    let namespace = NamespaceId::from(r.u32_le()?);
    let target = SchemaGenerationId::from_bytes(r.array32()?);
    let upper = r.memory_id()?;
    let cutoff_lsn = Lsn(r.u64_le()?);
    let expected_after = r.optional_memory()?;
    let next = match r.optional_memory()? {
        Some(id) => SchemaPageNext::After(id),
        None => SchemaPageNext::Exhausted,
    };
    let examined = r.u32_le()?;
    let count = r.u32_le()? as usize;
    check_counts(examined, count, MAX_SCHEMA_PAGE_ROWS)?;
    let mut rows = Reader::new(r.take(count * SOURCE_BYTES)?);
    if !r.is_at_end() {
        return Err(SchemaPageError::TrailingBytes);
    }
    let mut selected = Vec::with_capacity(count);
    for _ in 0..count {
        selected.push(SchemaPageSource {
            memory_id: rows.memory_id()?,
            source_revision: rows.u64_le()?,
        });
    }
    SchemaPage::new(
        identity,
        namespace,
        target,
        upper,
        cutoff_lsn,
        expected_after,
        next,
        examined,
        selected,
        MAX_SCHEMA_PAGE_ROWS,
    )
}

fn check_counts(examined: u32, selected: usize, max_rows: usize) -> Result<(), SchemaPageError> {
    let limit = max_rows.min(MAX_SCHEMA_PAGE_ROWS);
    if selected > limit || selected > examined as usize {
        return Err(SchemaPageError::Count {
            examined,
            selected,
            limit,
        });
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum SchemaPageError {
    #[error("invalid schema page identity: {0}")]
    Identity(#[source] SpaceLayoutError),
    #[error("schema page memory is outside its tenant namespace")]
    Scope,
    #[error("schema page requires a nonzero write cutoff")]
    Cutoff,
    #[error("invalid schema page cursor")]
    Cursor,
    #[error("schema page examined {examined} and selected {selected} with a limit of {limit}")]
    Count {
        examined: u32,
        selected: usize,
        limit: usize,
    },
    #[error("schema page selection is unordered or outside the examined range")]
    SelectionOrder,
    #[error("schema page selection lacks a source revision")]
    SourceRevision,
    #[error("invalid schema page bytes: {0}")]
    Read(#[from] WalPayloadError),
    #[error("trailing schema page bytes")]
    TrailingBytes,
}
