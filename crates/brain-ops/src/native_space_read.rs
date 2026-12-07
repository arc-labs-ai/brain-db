//! Where a native read of the caller's memories and claims is answered.
//!
//! A memory or claim of a created space lives in that space's exact
//! generation, so the caller's generation answers MEMORY_LIST and every
//! STATEMENT_GET, _HISTORY and _LIST, in that generation's own
//! `(namespace, space)`. Entities and relations are written to the namespace
//! store, so ENTITY_*, RELATION_* and GRAPH_FETCH read there.

use brain_core::SubjectId;
use brain_metadata::tables::memory::MemoryMetadata;
use brain_metadata::{GenerationKeyError, RowScope, SubjectDataKeys, TextReader};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    MemoryListRequest, StatementGetRequest, StatementHistoryRequest, StatementListRequest,
};

use crate::dispatch::{authorize_native_request, RequestCaller};
use crate::error::OpError;
use crate::handlers::memory_list::memory_list_in;
use crate::handlers::statement::{statement_get_in, statement_history_in, statement_list_in};

/// An authorized read of the caller's memories or claims.
#[derive(Clone, Debug)]
pub struct NativeSpaceRead(SpaceRead);

#[derive(Clone, Debug)]
enum SpaceRead {
    MemoryList(MemoryListRequest),
    StatementGet(StatementGetRequest),
    StatementHistory(StatementHistoryRequest),
    StatementList(StatementListRequest),
}

impl NativeSpaceRead {
    /// Whether the caller's exact generation answers `body`. Every request
    /// kind has one answer; a new kind must choose.
    #[must_use]
    pub fn serves(body: &RequestBody) -> bool {
        match body {
            RequestBody::MemoryList(_)
            | RequestBody::StatementGet(_)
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
            RequestBody::MemoryList(request) => SpaceRead::MemoryList(request),
            RequestBody::StatementGet(request) => SpaceRead::StatementGet(request),
            RequestBody::StatementHistory(request) => SpaceRead::StatementHistory(request),
            RequestBody::StatementList(request) => SpaceRead::StatementList(request),
            _ => return Err(OpError::InvalidRequest(
                "a space read is a MEMORY_LIST, STATEMENT_GET, STATEMENT_HISTORY or STATEMENT_LIST"
                    .into(),
            )),
        }))
    }

    /// Answer from one read transaction of the generation that owns `scope`.
    /// `keys` loads the generation's payload key of one memory subject.
    ///
    /// # Errors
    /// The read's refusal: NotFound for an absent or foreign statement,
    /// InvalidRequest for a bad limit, cursor, filter or predicate, and
    /// Internal for a listed memory whose text does not open.
    pub fn read<K: SubjectDataKeys>(
        self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
        keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    ) -> Result<ResponseBody, OpError> {
        Ok(match self.0 {
            SpaceRead::MemoryList(request) => {
                let mut texts = GenerationTexts::new(txn, scope, keys);
                ResponseBody::MemoryList(memory_list_in(txn, scope, request, |row| {
                    texts.text_of(row)
                })?)
            }
            SpaceRead::StatementGet(request) => {
                ResponseBody::StatementGet(statement_get_in(txn, scope, request)?)
            }
            SpaceRead::StatementHistory(request) => {
                ResponseBody::StatementHistory(statement_history_in(txn, scope, request)?)
            }
            SpaceRead::StatementList(request) => {
                ResponseBody::StatementList(statement_list_in(txn, scope, request)?)
            }
        })
    }
}

/// Memory texts of one generation, each opened under its own subject's
/// payload key. Consecutive rows of one subject share one loaded key.
struct GenerationTexts<'t, K, F> {
    txn: &'t redb::ReadTransaction,
    scope: RowScope,
    keys: F,
    loaded: Option<(Option<SubjectId>, K)>,
}

impl<'t, K, F> GenerationTexts<'t, K, F>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    fn new(txn: &'t redb::ReadTransaction, scope: RowScope, keys: F) -> Self {
        Self {
            txn,
            scope,
            keys,
            loaded: None,
        }
    }

    /// A text that exists and does not open refuses: an erased subject's
    /// memory is never listed as present and empty.
    fn text_of(&mut self, row: &MemoryMetadata) -> Result<Option<String>, OpError> {
        let subject = row.subject();
        let key = match &mut self.loaded {
            Some((loaded, key)) if *loaded == subject => key,
            slot => {
                let key = (self.keys)(subject)
                    .map_err(|e| OpError::Internal(format!("text key: {e}")))?;
                &mut slot.insert((subject, key)).1
            }
        };
        TextReader::open(self.txn, Some(&*key), self.scope)
            .and_then(|texts| texts.get_string_of_row(row))
            .map_err(|e| OpError::Internal(format!("text read: {e}")))
    }
}

#[cfg(test)]
mod tests;
