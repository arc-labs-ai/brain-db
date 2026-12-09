//! The body of a `SpaceSchema` WAL record.
//!
//! The record's envelope carries the space identity, the shard-local
//! namespace, the request id and the staging time. The body carries the rest
//! of the request: `schema u8 | digest (32) | validator version u32 |
//! expected version u32 | mode u8 | declarations`. A merge or replace carries
//! the declarations in the stored-schema encoding; a drop carries a `u16`
//! count of qualified names. A record is replayed from these validated
//! declarations, never from schema text, and a record accepted by a newer
//! validator than this build's is refused.

use brain_storage::wal::payload::{SpaceRequestPayloadError, SpaceSchemaPayload};

use super::decl::QualifiedName;
use super::store::{put_decls, put_name, read_decls, Reader};
use super::{
    SpaceSchemaInvalid, SpaceSchemaMode, SpaceSchemaModeKind, SpaceSchemaOrigin, SpaceSchemaRequest,
};
use crate::tables::schema_version::VALIDATOR_VERSION;

const BODY_SCHEMA: u8 = 1;

/// A `SpaceSchema` record that cannot become a request, or a request that
/// cannot become a record.
#[derive(Debug, thiserror::Error)]
pub enum SpaceSchemaBodyError {
    #[error("schema record body is malformed")]
    Malformed,
    #[error("schema record body schema {0} is unknown")]
    BodySchema(u8),
    #[error("schema record was accepted by validator {0}, newer than this build's")]
    Validator(u32),
    #[error("schema record request: {0}")]
    Invalid(#[from] SpaceSchemaInvalid),
    #[error("schema record envelope: {0}")]
    Envelope(#[from] SpaceRequestPayloadError),
}

impl SpaceSchemaRequest {
    /// The WAL record that applies this request to its space, stamped with
    /// this build's validator version.
    pub fn to_record(&self) -> Result<SpaceSchemaPayload, SpaceSchemaBodyError> {
        let mut body = Vec::new();
        body.push(BODY_SCHEMA);
        body.extend_from_slice(&self.origin.request_digest);
        body.extend_from_slice(&VALIDATOR_VERSION.to_be_bytes());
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
        let schema = reader.u8().ok_or(SpaceSchemaBodyError::Malformed)?;
        if schema != BODY_SCHEMA {
            return Err(SpaceSchemaBodyError::BodySchema(schema));
        }
        let request_digest: [u8; 32] = reader
            .take(32)
            .and_then(|digest| digest.try_into().ok())
            .ok_or(SpaceSchemaBodyError::Malformed)?;
        let validator = reader.u32().ok_or(SpaceSchemaBodyError::Malformed)?;
        if validator > VALIDATOR_VERSION {
            return Err(SpaceSchemaBodyError::Validator(validator));
        }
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
