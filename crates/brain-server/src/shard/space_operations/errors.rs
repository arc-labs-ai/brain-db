//! How a space's failures answer the caller and the extractor port.

use brain_metadata::{
    SpaceClaimCorruption, SpaceClaimError, SpaceDerivationCorruption, SpaceDerivationError,
};
use brain_ops::OpError;
use brain_planner::executor::ResidentSpaceRecordsError;
use brain_workers::workers::SpaceDerivationPortError;

use super::custody::{CustodyError, CustodyOpenError};

/// How a refused custody access answers its caller. A latched custody fault
/// refuses every write in the namespace until custody is reopened.
pub fn custody_refusal(error: CustodyError) -> OpError {
    match error {
        CustodyError::Faulted(detail) => OpError::PermanentFault(format!(
            "namespace key custody requires reconciliation: {detail}"
        )),
        CustodyError::Lost(lost) => CustodyOpenError::Keystore(lost).into(),
        CustodyError::Uncertain(error) | CustodyError::Key(error) => unavailable(error),
    }
}

pub fn claim_error(error: ResidentSpaceRecordsError) -> OpError {
    match error {
        ResidentSpaceRecordsError::Claim(SpaceClaimError::InvalidClaim(
            brain_metadata::SpaceClaimInvalid::ForeignEvidence(memory),
        )) => OpError::evidence_not_found(memory),
        ResidentSpaceRecordsError::Claim(SpaceClaimError::InvalidClaim(invalid)) => {
            use brain_metadata::SpaceClaimInvalid as Invalid;
            match &invalid {
                Invalid::EvidenceCount => invalid_field("evidence", &invalid),
                Invalid::UnknownPredicate(_) => invalid_field("predicate", &invalid),
                Invalid::Validity => invalid_field("valid_to_unix_nanos", &invalid),
                _ => OpError::InvalidRequest(invalid.to_string()),
            }
        }
        ResidentSpaceRecordsError::Claim(SpaceClaimError::EvidenceNotFound(memory)) => {
            OpError::evidence_not_found(memory)
        }
        ResidentSpaceRecordsError::Claim(SpaceClaimError::Corruption(
            SpaceClaimCorruption::ConflictingRepeat,
        )) => {
            OpError::Conflict("STATEMENT_CREATE request_id was used with different inputs".into())
        }
        ResidentSpaceRecordsError::Claim(SpaceClaimError::Statement(error)) => OpError::from(error),
        other => unavailable(other),
    }
}

/// The space faulted on a write only replay at restart reconciles.
pub fn owner_faulted() -> OpError {
    OpError::PermanentFault("space requires replay reconciliation".into())
}

/// A space with no placement was never created, so no retry can succeed until
/// the caller creates it. Every other selection failure leaves the namespace's
/// storage temporarily unavailable.
pub fn selection_failure(error: brain_metadata::ActiveSpaceSelectionError) -> OpError {
    match error {
        brain_metadata::ActiveSpaceSelectionError::MissingPlacement => space_not_created(),
        other => unavailable(other),
    }
}

/// A space whose SPACE_DELETE is under way is answered as absent.
pub fn space_retiring() -> OpError {
    OpError::NotFound {
        what: "space",
        detail: "this space is being deleted".into(),
    }
}

pub fn space_not_created() -> OpError {
    OpError::NotFound {
        what: "space",
        detail: "this space was never created; create it with SPACE_CREATE first".into(),
    }
}

/// A resident generation's refusal: backpressure when its admission lanes
/// are full or draining, otherwise temporarily unavailable storage.
pub fn use_refusal(error: ResidentSpaceRecordsError) -> OpError {
    OpError::space_records(error, unavailable)
}

pub fn unavailable(error: impl std::fmt::Display) -> OpError {
    OpError::NamespaceStorageUnavailable {
        detail: error.to_string(),
    }
}

pub fn invalid_graph(invalid: brain_metadata::SpaceDerivationInvalid) -> OpError {
    use brain_metadata::SpaceDerivationInvalid as Invalid;
    let field = match &invalid {
        Invalid::ForeignEvidence(memory) => return OpError::evidence_not_found(*memory),
        Invalid::EvidenceCount => "evidence",
        Invalid::Validity => "valid_to_unix_nanos",
        Invalid::UnknownRelationType(_) => "relation_type",
        _ => return OpError::InvalidRequest(invalid.to_string()),
    };
    invalid_field(field, &invalid)
}

/// A refusal of one named request field, its reason the refusal's sentence.
pub fn invalid_field(field: &str, reason: &dyn std::fmt::Display) -> OpError {
    OpError::InvalidField {
        field: field.into(),
        expected: None,
        actual: None,
        reason: reason.to_string(),
    }
}

pub fn derivation_error(error: ResidentSpaceRecordsError) -> OpError {
    use brain_metadata::relation::ops::RelationOpError;
    let ResidentSpaceRecordsError::Derivation(error) = error else {
        return unavailable(error);
    };
    match error {
        SpaceDerivationError::Invalid(invalid) => invalid_graph(invalid),
        SpaceDerivationError::EvidenceNotFound(memory) => OpError::evidence_not_found(memory),
        SpaceDerivationError::EntityNotFound(entity)
        | SpaceDerivationError::Relation(RelationOpError::UnknownEntity(entity)) => {
            OpError::NotFound {
                what: "entity",
                detail: format!("entity {entity:?} is not live in this space"),
            }
        }
        SpaceDerivationError::Corruption(SpaceDerivationCorruption::ConflictingRepeat) => {
            OpError::Conflict("graph write request_id was used with different inputs".into())
        }
        SpaceDerivationError::Relation(
            error @ (RelationOpError::Storage(_) | RelationOpError::Table(_)),
        ) => unavailable(error),
        SpaceDerivationError::Relation(error) => OpError::InvalidRequest(error.to_string()),
        SpaceDerivationError::Entity(error) => OpError::from(error),
        SpaceDerivationError::RelationType(error) => OpError::from(error),
        SpaceDerivationError::Statement(error) => OpError::from(error),
        other => unavailable(other),
    }
}

/// Milliseconds the extractor waits on backpressure that gave no estimate.
const BACKPRESSURE_RETRY_AFTER_MS: u32 = 1000;

/// How the extractor reads a space's refusal: backpressure is a full queue the
/// extractor retries after the refusal's own hint, a removed space is
/// dropped, a refused record is abandoned, and anything else is retried later.
pub fn port_error(error: OpError) -> SpaceDerivationPortError {
    match error {
        error @ (OpError::Overloaded(_) | OpError::SpaceWriteBackpressure { .. }) => {
            SpaceDerivationPortError::QueueFull {
                retry_after_ms: error
                    .retry_after_ms()
                    .unwrap_or(BACKPRESSURE_RETRY_AFTER_MS),
            }
        }
        OpError::NotFound { what: "space", .. } => SpaceDerivationPortError::SpaceGone,
        error @ (OpError::InvalidRequest(_)
        | OpError::InvalidField { .. }
        | OpError::Refused(_)
        | OpError::NotFound { .. }
        | OpError::Conflict(_)
        | OpError::MemoryLifecycle(_)) => SpaceDerivationPortError::Refused(error.to_string()),
        other => SpaceDerivationPortError::Unavailable(other.to_string()),
    }
}

pub fn port_unavailable(error: impl std::fmt::Display) -> SpaceDerivationPortError {
    SpaceDerivationPortError::Unavailable(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_protocol::error::MemoryLifecycleReason;

    #[test]
    fn memories_lifecycle_error_wire_extraction_refusal() {
        let error = OpError::MemoryLifecycle(MemoryLifecycleReason::Forgotten);
        let refusal = port_error(error);
        assert!(
            matches!(refusal, SpaceDerivationPortError::Refused(_)),
            "{refusal:?}"
        );
    }
}
