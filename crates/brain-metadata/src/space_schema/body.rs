//! The body of a `SpaceSchema` WAL record.
//!
//! The record's envelope carries the space identity, the shard-local
//! namespace, the request id and the staging time. The body carries the rest
//! of the request: digest (32 bytes), expected revision (u32), mode (u8),
//! and declarations. Merge and replace carry typed declarations. Drop carries
//! a u32 count followed by qualified names.

use brain_storage::wal::payload::{SpaceRequestPayloadError, SpaceSchemaPayload};

use super::decl::{QualifiedName, SpaceSchemaDecls, MAX_SPACE_DROP_NAMES};
use super::store::{put_decls, put_name, read_decls, Reader};
use super::{
    SpaceSchemaInvalid, SpaceSchemaMode, SpaceSchemaModeKind, SpaceSchemaOrigin, SpaceSchemaRequest,
};

const REQUEST_HEADER_BYTES: usize = 32 + 4 + 1;

/// A `SpaceSchema` record that cannot become a request, or a request that
/// cannot become a record.
#[derive(Debug, thiserror::Error)]
pub enum SpaceSchemaBodyError {
    #[error("schema record body is malformed")]
    Malformed,
    #[error("schema record request: {0}")]
    Invalid(#[from] SpaceSchemaInvalid),
    #[error("schema record envelope: {0}")]
    Envelope(#[from] SpaceRequestPayloadError),
}

impl SpaceSchemaRequest {
    /// The WAL record that applies this request to its space.
    pub fn to_record(&self) -> Result<SpaceSchemaPayload, SpaceSchemaBodyError> {
        let mut body = Vec::with_capacity(REQUEST_HEADER_BYTES);
        body.extend_from_slice(&self.origin.request_digest);
        body.extend_from_slice(&self.expected_version.to_le_bytes());
        body.push(self.mode.kind().as_u8());
        match &self.mode {
            SpaceSchemaMode::Merge(decls) | SpaceSchemaMode::Replace(decls) => {
                decls.append_overlay(&mut body)?;
            }
            SpaceSchemaMode::Drop { qualified_names } => {
                let count = u32::try_from(qualified_names.len()).expect("drop name bound fits u32");
                body.extend_from_slice(&count.to_le_bytes());
                for name in qualified_names {
                    put_name(&mut body, name.as_str())?;
                }
            }
        }
        Ok(SpaceSchemaPayload::new(
            self.origin.identity,
            self.origin.namespace,
            self.origin.request_id,
            self.origin.at_unix_nanos,
            body,
        )?)
    }

    /// The request `record` carries. Every check [`SpaceSchemaRequest::new`]
    /// makes runs again, so a record decodes to a request only when the
    /// request could have been built.
    pub fn from_record(record: &SpaceSchemaPayload) -> Result<Self, SpaceSchemaBodyError> {
        let (header, body) = record
            .body()
            .split_at_checked(REQUEST_HEADER_BYTES)
            .ok_or(SpaceSchemaBodyError::Malformed)?;
        let mut reader = Reader::new(header);
        let request_digest: [u8; 32] = reader
            .take(32)
            .and_then(|digest| digest.try_into().ok())
            .ok_or(SpaceSchemaBodyError::Malformed)?;
        let expected_version = reader.u32().ok_or(SpaceSchemaBodyError::Malformed)?;
        let kind = reader
            .u8()
            .and_then(SpaceSchemaModeKind::from_u8)
            .ok_or(SpaceSchemaBodyError::Malformed)?;
        let mode = match kind {
            SpaceSchemaModeKind::Merge => {
                SpaceSchemaMode::Merge(SpaceSchemaDecls::decode_overlay(body)?)
            }
            SpaceSchemaModeKind::Replace => {
                SpaceSchemaMode::Replace(SpaceSchemaDecls::decode_overlay(body)?)
            }
            SpaceSchemaModeKind::Drop => {
                let mut reader = Reader::new(body);
                let count = reader.u32().ok_or(SpaceSchemaBodyError::Malformed)? as usize;
                if count == 0 || count > MAX_SPACE_DROP_NAMES {
                    return Err(SpaceSchemaInvalid::DropNames.into());
                }
                let mut qualified_names = Vec::new();
                for _ in 0..count {
                    let name = reader.name().ok_or(SpaceSchemaBodyError::Malformed)?;
                    qualified_names.push(QualifiedName::new(name)?);
                }
                if !reader.is_empty() {
                    return Err(SpaceSchemaBodyError::Malformed);
                }
                SpaceSchemaMode::Drop { qualified_names }
            }
        };
        let origin = SpaceSchemaOrigin {
            identity: record.identity(),
            namespace: record.local_namespace(),
            request_id: record.request_id(),
            request_digest,
            at_unix_nanos: record.at_unix_nanos(),
        };
        Ok(Self::new(origin, mode, expected_version)?)
    }
}

impl SpaceSchemaDecls {
    /// Sealed overlays carry full predicate declarations, including structural
    /// role clauses and their quantity `of` references.
    fn append_overlay(&self, bytes: &mut Vec<u8>) -> Result<(), SpaceSchemaBodyError> {
        put_decls(bytes, self)?;
        Ok(())
    }

    pub fn encode_overlay(&self) -> Result<Vec<u8>, SpaceSchemaBodyError> {
        let mut bytes = Vec::new();
        self.append_overlay(&mut bytes)?;
        Ok(bytes)
    }

    pub fn decode_overlay(bytes: &[u8]) -> Result<Self, SpaceSchemaBodyError> {
        let mut reader = Reader::new(bytes);
        let declarations = read_decls(&mut reader).ok_or(SpaceSchemaBodyError::Malformed)?;
        if !reader.is_empty() {
            return Err(SpaceSchemaBodyError::Malformed);
        }
        Ok(declarations)
    }
}
