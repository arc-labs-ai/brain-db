//! Extractor introspection wire-op handler — `EXTRACTOR_LIST`.
//!
//! Extraction is always-on; there is no runtime enable/disable path.
//! `LIST` is read-only and serves off the direct-rtxn path.
//!
//! # The listing is scoped to the caller
//!
//! A caller sees the extractors its own namespace declared, plus the system
//! namespace's built-ins, which serve every tenant. Within its namespace it
//! sees what its effective space resolves — its own overlays and the
//! namespace base, never a sibling space's.
//!
//! The scope comes from the authenticated identity (or the effective one an
//! `act_as` request resolved to), never from the request body, so there is
//! nothing here for a caller to point at another tenant's declarations with.

use brain_metadata::extractor::ops::{extractor_list_resolved, ExtractorOpError};
use brain_protocol::{
    ExtractorListItem, ExtractorListRequest, ExtractorListResponseFrame, EXTRACTOR_LIST_MAX_LIMIT,
    EXTRACTOR_LIST_MAX_SCAN,
};

use crate::context::OpsContext;
use crate::dispatch::RequestCaller;
use crate::error::OpError;
use crate::handlers::list_page::{name_cursor, page_limit};

// ---------------------------------------------------------------------------
// EXTRACTOR_LIST
// ---------------------------------------------------------------------------

/// One page of the extractors the caller's effective space resolves, in
/// qualified-name order.
///
/// # Errors
/// `InvalidField` naming `limit` outside `1..=EXTRACTOR_LIST_MAX_LIMIT` or
/// naming a `cursor` that is not a qualified name; Internal when the
/// registry does not read.
pub async fn handle_extractor_list(
    req: ExtractorListRequest,
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<ExtractorListResponseFrame, OpError> {
    let limit = page_limit(req.limit, EXTRACTOR_LIST_MAX_LIMIT)?;
    let after = name_cursor(&req.cursor)?;
    // The system namespace's extractors are listed alongside the caller's own
    // because they serve every tenant that has not declared its own.
    let namespaces = [
        caller.namespace.as_str(),
        brain_extractors::SYSTEM_NAMESPACE,
    ];
    let (rows, next) = {
        let rtxn = ctx
            .executor
            .tenant_store()?
            .read_txn()
            .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
        extractor_list_resolved(
            &rtxn,
            ctx.executor.caller_space.0.into_bytes(),
            &namespaces,
            after,
            limit,
            EXTRACTOR_LIST_MAX_SCAN,
        )
        .map_err(map_extractor_op_error)?
        .into_parts()
    };
    let items: Vec<ExtractorListItem> = rows
        .into_iter()
        .map(|r| ExtractorListItem {
            extractor_id: r.extractor_id,
            namespace: r.namespace,
            name: r.name,
            kind: r.kind,
            schema_version: r.schema_version,
            created_at_unix_nanos: r.created_at_unix_nanos,
        })
        .collect();
    Ok(ExtractorListResponseFrame {
        items,
        next_cursor: next.map(String::into_bytes).unwrap_or_default(),
    })
}

fn map_extractor_op_error(e: ExtractorOpError) -> OpError {
    match e {
        ExtractorOpError::NotFound { id } => OpError::NotFound {
            what: "extractor",
            detail: format!("id {}", id.raw()),
        },
        ExtractorOpError::InvalidIdentifier { reason } => {
            OpError::InvalidRequest(reason.to_string())
        }
        ExtractorOpError::AlreadyExists { qname, existing_id } => OpError::Conflict(format!(
            "extractor {qname:?} already exists with id {}",
            existing_id.raw()
        )),
        other => OpError::Internal(other.to_string()),
    }
}
