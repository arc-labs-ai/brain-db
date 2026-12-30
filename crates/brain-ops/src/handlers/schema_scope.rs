//! Error mapping for schema storage.

use brain_metadata::schema::store::SchemaStoreError;
use brain_planner::WriterError;

use crate::error::OpError;

/// Map a schema-store fault to the status the caller should see.
pub fn map_schema_store_error(e: SchemaStoreError) -> OpError {
    match e {
        SchemaStoreError::VersionOverflow { namespace } => OpError::Conflict(format!(
            "schema_version overflow for namespace {namespace:?}"
        )),
        other => OpError::Internal(other.to_string()),
    }
}

/// Map a writer fault to the status the caller should see.
pub fn map_writer_err(err: WriterError) -> OpError {
    match err {
        WriterError::Conflict(msg) => OpError::Conflict(msg),
        WriterError::Refused(refusal) => OpError::Refused(refusal),
        WriterError::NotFound { what, detail } => OpError::NotFound { what, detail },
        WriterError::InvalidRequest(msg) => OpError::InvalidRequest(msg),
        err @ (WriterError::PendingIndexFull { .. } | WriterError::PublicationTurnDeadline) => {
            OpError::Overloaded(err.to_string())
        }
        WriterError::Internal(msg) => OpError::Internal(msg),
        WriterError::StorageFaulted { detail } => OpError::ShardStorageFaulted { detail },
        err @ (WriterError::StoreAdmission(_)
        | WriterError::MetadataOpen(_)
        | WriterError::MetadataCommit(_)
        | WriterError::IdempotencyLookup(_)
        | WriterError::MetadataReopenRequired(_)) => {
            OpError::ExecError(brain_planner::ExecError::WriterFailed(err))
        }
    }
}
