//! Where a native STATEMENT_GET, _HISTORY or _LIST is answered.
//!
//! A claim lives in its space's exact generation, so the caller's
//! generation answers every read of the caller's claims, in that
//! generation's own `(namespace, space)`.

use brain_metadata::RowScope;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{StatementGetRequest, StatementHistoryRequest, StatementListRequest};

use crate::dispatch::{authorize_native_request, RequestCaller};
use crate::error::OpError;
use crate::handlers::statement::{statement_get_in, statement_history_in, statement_list_in};

/// An authorized statement read of the caller's claims.
#[derive(Clone, Debug)]
pub struct NativeClaimRead(ClaimRead);

#[derive(Clone, Debug)]
enum ClaimRead {
    Get(StatementGetRequest),
    History(StatementHistoryRequest),
    List(StatementListRequest),
}

impl NativeClaimRead {
    /// Whether the caller's exact generation answers `body`. Every request
    /// kind has one answer; a new kind must choose.
    #[must_use]
    pub fn serves(body: &RequestBody) -> bool {
        match body {
            RequestBody::StatementGet(_)
            | RequestBody::StatementHistory(_)
            | RequestBody::StatementList(_) => true,
            RequestBody::Hello(_)
            | RequestBody::Auth(_)
            | RequestBody::Encode(_)
            | RequestBody::EncodeVectorDirect(_)
            | RequestBody::Recall(_)
            | RequestBody::Plan(_)
            | RequestBody::Reason(_)
            | RequestBody::Forget(_)
            | RequestBody::Link(_)
            | RequestBody::Unlink(_)
            | RequestBody::MemoryList(_)
            | RequestBody::MemoryInspect(_)
            | RequestBody::GraphFetch(_)
            | RequestBody::Subscribe(_)
            | RequestBody::Unsubscribe(_)
            | RequestBody::GetCapabilities(_)
            | RequestBody::TxnBegin(_)
            | RequestBody::TxnCommit(_)
            | RequestBody::TxnAbort(_)
            | RequestBody::CancelStream(_)
            | RequestBody::Ping(_)
            | RequestBody::ClientPong(_)
            | RequestBody::Bye(_)
            | RequestBody::AdminListMergeProposals(_)
            | RequestBody::AdminApproveMerge(_)
            | RequestBody::AdminRejectMerge(_)
            | RequestBody::AdminListPendingContradictions(_)
            | RequestBody::EntityCreate(_)
            | RequestBody::EntityGet(_)
            | RequestBody::EntityUpdate(_)
            | RequestBody::EntityRename(_)
            | RequestBody::EntityMerge(_)
            | RequestBody::EntityUnmerge(_)
            | RequestBody::EntityResolve(_)
            | RequestBody::EntityList(_)
            | RequestBody::EntityTypeList(_)
            | RequestBody::EntityTombstone(_)
            | RequestBody::StatementCreate(_)
            | RequestBody::StatementSupersede(_)
            | RequestBody::StatementTombstone(_)
            | RequestBody::StatementRetract(_)
            | RequestBody::StatementResolveConflict(_)
            | RequestBody::StatementVoid(_)
            | RequestBody::StatementRetier(_)
            | RequestBody::RelationCreate(_)
            | RequestBody::RelationGet(_)
            | RequestBody::RelationSupersede(_)
            | RequestBody::RelationTombstone(_)
            | RequestBody::RelationListFrom(_)
            | RequestBody::RelationListTo(_)
            | RequestBody::RelationTraverse(_)
            | RequestBody::SchemaUpload(_)
            | RequestBody::SchemaGet(_)
            | RequestBody::SchemaList(_)
            | RequestBody::SchemaValidate(_)
            | RequestBody::SchemaReplace(_)
            | RequestBody::SchemaDrop(_)
            | RequestBody::ExtractorList(_)
            | RequestBody::QueryExplain(_)
            | RequestBody::QueryTrace(_)
            | RequestBody::MaterializeProcedural(_)
            | RequestBody::SpaceCreate(_)
            | RequestBody::SpaceList(_)
            | RequestBody::SpaceDelete(_)
            | RequestBody::SessionCreate(_)
            | RequestBody::SessionList(_)
            | RequestBody::SessionDelete(_)
            | RequestBody::LlmCredentialPut(_)
            | RequestBody::LlmCredentialGet(_)
            | RequestBody::LlmCredentialDelete(_)
            | RequestBody::LlmCredentialVerify(_)
            | RequestBody::EmbedCredentialPut(_)
            | RequestBody::EmbedCredentialGet(_)
            | RequestBody::EmbedCredentialDelete(_) => false,
        }
    }

    /// Authorize `body` for the effective caller: the RECALL permission and
    /// the caller's own namespace.
    ///
    /// # Errors
    /// The authorization refusal, or `InvalidRequest` for a request this
    /// type does not serve.
    pub fn prepare(caller: &RequestCaller, body: RequestBody) -> Result<Self, OpError> {
        authorize_native_request(caller, &body)?;
        Ok(Self(match body {
            RequestBody::StatementGet(request) => ClaimRead::Get(request),
            RequestBody::StatementHistory(request) => ClaimRead::History(request),
            RequestBody::StatementList(request) => ClaimRead::List(request),
            _ => {
                return Err(OpError::InvalidRequest(
                    "a claim read is a STATEMENT_GET, STATEMENT_HISTORY or STATEMENT_LIST".into(),
                ))
            }
        }))
    }

    /// Answer from one read transaction of the generation that owns `scope`.
    ///
    /// # Errors
    /// The statement read's refusal: NotFound for an absent or foreign
    /// statement, InvalidRequest for a bad limit, cursor or predicate.
    pub fn read(
        self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
    ) -> Result<ResponseBody, OpError> {
        Ok(match self.0 {
            ClaimRead::Get(request) => {
                ResponseBody::StatementGet(statement_get_in(txn, scope, request)?)
            }
            ClaimRead::History(request) => {
                ResponseBody::StatementHistory(statement_history_in(txn, scope, request)?)
            }
            ClaimRead::List(request) => {
                ResponseBody::StatementList(statement_list_in(txn, scope, request)?)
            }
        })
    }
}

#[cfg(test)]
mod tests;
