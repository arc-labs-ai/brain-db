//! The body of a `SpaceSchema` WAL record.
//!
//! The record's envelope carries the space identity, the shard-local
//! namespace, the request id and the staging time. The body carries the rest
//! of the request: digest (32 bytes), expected revision (u32), mode (u8),
//! and declarations. Merge and replace carry typed declarations. Drop carries
//! a u16 count followed by qualified names.

use brain_storage::wal::payload::{SpaceRequestPayloadError, SpaceSchemaPayload};

use super::decl::QualifiedName;
use super::store::{put_decls, put_name, read_decls, Reader};
use super::{
    SpaceSchemaInvalid, SpaceSchemaMode, SpaceSchemaModeKind, SpaceSchemaOrigin, SpaceSchemaRequest,
};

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
        let mut body = Vec::new();
        body.extend_from_slice(&self.origin.request_digest);
        body.extend_from_slice(&self.expected_version.to_be_bytes());
        body.push(self.mode.kind().as_u8());
        match &self.mode {
            SpaceSchemaMode::Merge(decls) | SpaceSchemaMode::Replace(decls) => {
                put_decls(&mut body, decls);
            }
            SpaceSchemaMode::Drop { qualified_names } => {
                let count = u16::try_from(qualified_names.len()).expect("drop name bound fits u16");
                body.extend_from_slice(&count.to_be_bytes());
                for name in qualified_names {
                    put_name(&mut body, name.as_str());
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
        let mut reader = Reader::new(record.body());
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
            SpaceSchemaModeKind::Merge => SpaceSchemaMode::Merge(
                read_decls(&mut reader).ok_or(SpaceSchemaBodyError::Malformed)?,
            ),
            SpaceSchemaModeKind::Replace => SpaceSchemaMode::Replace(
                read_decls(&mut reader).ok_or(SpaceSchemaBodyError::Malformed)?,
            ),
            SpaceSchemaModeKind::Drop => {
                let count = reader.u16().ok_or(SpaceSchemaBodyError::Malformed)?;
                let mut qualified_names = Vec::with_capacity(usize::from(count));
                for _ in 0..count {
                    let name = reader.name().ok_or(SpaceSchemaBodyError::Malformed)?;
                    qualified_names.push(QualifiedName::new(name)?);
                }
                SpaceSchemaMode::Drop { qualified_names }
            }
        };
        if !reader.is_empty() {
            return Err(SpaceSchemaBodyError::Malformed);
        }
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
