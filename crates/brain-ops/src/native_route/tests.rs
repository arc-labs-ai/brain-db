use super::*;
use brain_protocol::envelope::request::*;

use crate::error::{ErrorCode, OpError};

const EXACT: SpaceId = SpaceId(uuid::Uuid::from_bytes([7; 16]));

fn plan() -> RequestBody {
    RequestBody::Plan(PlanRequest {
        start: PlanState::ByText("start".into()),
        goal: PlanState::ByText("goal".into()),
        budget: PlanBudget {
            max_steps: 4,
            max_wall_time_ms: 100,
            max_branches_explored: 8,
        },
        strategy_hint: None,
        session_filter: None,
        request_id: None,
        txn_id: None,
        trace: false,
        act_as: None,
    })
}

fn reason() -> RequestBody {
    RequestBody::Reason(ReasonRequest {
        observation: ObservationInput::ByText("observed".into()),
        depth: 1,
        confidence_threshold: 0.5,
        session_filter: None,
        max_inferences: 4,
        budget_wall_time_ms: 100,
        request_id: None,
        txn_id: None,
        trace: false,
        act_as: None,
    })
}

fn query_trace() -> RequestBody {
    RequestBody::QueryTrace(QueryTraceRequest {
        query: QueryRequest {
            text: "cue".into(),
            entity_anchor: None,
            kind_filter: Vec::new(),
            predicate_filter: Vec::new(),
            session_filter: None,
            time_filter: None,
            as_of_record_time_unix_nanos: None,
            confidence_min: None,
            include_tombstoned: false,
            include_superseded: false,
            limit: 10,
            retrievers: RetrieverSelectionWire::Auto,
            fusion_config: None,
            request_id: [1; 16],
        },
        act_as: None,
    })
}

fn materialize() -> RequestBody {
    RequestBody::MaterializeProcedural(MaterializeProceduralRequest {
        space_id: [0; 16],
        session_filter: None,
        top_k: 0,
        min_confidence: 0.0,
        categories: Vec::new(),
        request_id: [2; 16],
        act_as: None,
    })
}

fn session_list() -> RequestBody {
    RequestBody::SessionList(SessionListRequest {
        limit: 0,
        act_as: None,
    })
}

fn forget(txn_id: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id: 1,
        mode: ForgetMode::Soft,
        request_id: [3; 16],
        txn_id,
        act_as: None,
    })
}

fn resolve(allow_create: bool) -> RequestBody {
    RequestBody::EntityResolve(EntityResolveRequest {
        candidate_name: "Acme".into(),
        resolution_context: String::new(),
        entity_type_hint: 0,
        allow_create,
        request_id: [4; 16],
        act_as: None,
    })
}

/// Every verb an exact generation does not answer, with its refused
/// operation name and reason.
fn exact_space_refusals() -> Vec<(RequestBody, &'static str, ExactSpaceRefusalReason)> {
    use ExactSpaceRefusalReason as Reason;
    vec![
        (plan(), "PLAN", Reason::NoGenerationReader),
        (reason(), "REASON", Reason::NoGenerationReader),
        (query_trace(), "QUERY_TRACE", Reason::NoGenerationReader),
        (
            RequestBody::SessionCreate(SessionCreateRequest {
                session_id: 9,
                title: None,
                request_id: [5; 16],
                act_as: None,
            }),
            "SESSION_CREATE",
            Reason::ImplicitSession,
        ),
        (
            RequestBody::AdminListMergeProposals(AdminListMergeProposalsRequest { limit: 1 }),
            "ADMIN_LIST_MERGE_PROPOSALS",
            Reason::NoGenerationRecord,
        ),
        (
            RequestBody::AdminApproveMerge(AdminApproveMergeRequest {
                proposal_id: [6; 16],
                request_id: [7; 16],
            }),
            "ADMIN_APPROVE_MERGE",
            Reason::NoGenerationRecord,
        ),
        (
            RequestBody::AdminRejectMerge(AdminRejectMergeRequest {
                proposal_id: [6; 16],
                request_id: [8; 16],
            }),
            "ADMIN_REJECT_MERGE",
            Reason::NoGenerationRecord,
        ),
        (
            RequestBody::AdminListPendingContradictions(AdminListPendingContradictionsRequest {
                limit: 1,
            }),
            "ADMIN_LIST_PENDING_CONTRADICTIONS",
            Reason::NoGenerationRecord,
        ),
        (
            RequestBody::SpaceDelete(SpaceDeleteRequest {
                request_id: [9; 16],
                act_as: None,
            }),
            "SPACE_DELETE",
            Reason::NamespaceStore,
        ),
        (
            RequestBody::SessionDelete(SessionDeleteRequest {
                session_id: 9,
                hard: false,
                request_id: [10; 16],
                act_as: None,
            }),
            "SESSION_DELETE",
            Reason::NamespaceStore,
        ),
    ]
}

#[test]
fn exact_caller_refuses_every_unrouted_verb() {
    for (body, operation, reason) in exact_space_refusals() {
        let NativeRoute::Refused(refusal) = NativeRoute::of(&body, EXACT) else {
            panic!("{operation} must be refused for an exact space");
        };
        assert_eq!(refusal.operation(), operation);
        assert_eq!(refusal.reason(), reason, "{operation}");
        assert!(
            refusal
                .to_string()
                .starts_with(&format!("{operation} is not supported on an exact space")),
            "{refusal}"
        );
    }
}

#[test]
fn nil_caller_keeps_the_namespace_route() {
    for (body, operation, _) in exact_space_refusals() {
        assert_eq!(
            NativeRoute::of(&body, SpaceId::NIL),
            NativeRoute::Namespace,
            "{operation}"
        );
    }
    assert_eq!(
        NativeRoute::of(&session_list(), SpaceId::NIL),
        NativeRoute::Namespace
    );
    assert_eq!(
        NativeRoute::of(&materialize(), SpaceId::NIL),
        NativeRoute::Namespace
    );
}

#[test]
fn exact_caller_reads_sessions_and_procedural_claims_from_its_generation() {
    assert_eq!(NativeRoute::of(&session_list(), EXACT), NativeRoute::Owner);
    assert_eq!(NativeRoute::of(&materialize(), EXACT), NativeRoute::Owner);
}

#[test]
fn transaction_members_and_single_operations_keep_their_route() {
    for space in [EXACT, SpaceId::NIL] {
        assert_eq!(NativeRoute::of(&forget(None), space), NativeRoute::Owner);
        assert_eq!(
            NativeRoute::of(&forget(Some([1; 16])), space),
            NativeRoute::Transaction
        );
        assert_eq!(NativeRoute::of(&resolve(false), space), NativeRoute::Owner);
    }
}

#[test]
fn graph_and_statement_edits_are_refused_for_every_caller() {
    let edits = [
        (
            resolve(true),
            "ENTITY_RESOLVE",
            ExactSpaceRefusalReason::GraphEdit,
        ),
        (
            RequestBody::EntityTombstone(EntityTombstoneRequest {
                entity_id: [1; 16],
                reason: "gone".into(),
                request_id: [11; 16],
                act_as: None,
            }),
            "ENTITY_TOMBSTONE",
            ExactSpaceRefusalReason::GraphEdit,
        ),
        (
            RequestBody::StatementTombstone(StatementTombstoneRequest {
                statement_id: [1; 16],
                reason: 0,
                reason_message: String::new(),
                request_id: [12; 16],
                act_as: None,
            }),
            "STATEMENT_TOMBSTONE",
            ExactSpaceRefusalReason::StatementEdit,
        ),
    ];
    for (body, operation, reason) in edits {
        for space in [EXACT, SpaceId::NIL] {
            let NativeRoute::Refused(refusal) = NativeRoute::of(&body, space) else {
                panic!("{operation} is refused");
            };
            assert_eq!((refusal.operation(), refusal.reason()), (operation, reason));
        }
    }
}

#[test]
fn namespace_wide_state_is_served_for_every_caller() {
    for space in [EXACT, SpaceId::NIL] {
        assert_eq!(
            NativeRoute::of(
                &RequestBody::SpaceList(SpaceListRequest {
                    limit: 10,
                    act_as: None
                }),
                space
            ),
            NativeRoute::Namespace
        );
        assert_eq!(
            NativeRoute::of(
                &RequestBody::GetCapabilities(GetCapabilitiesRequest::default()),
                space
            ),
            NativeRoute::Namespace
        );
    }
}

#[test]
fn refusal_is_an_invalid_request_with_no_server_detail() {
    let NativeRoute::Refused(refusal) = NativeRoute::of(&plan(), EXACT) else {
        panic!("PLAN is refused for an exact space");
    };
    let error = OpError::ExactSpaceUnsupported(refusal);
    assert_eq!(error.error_code(), ErrorCode::InvalidRequest);
    assert_eq!(error.server_detail(), None);
    assert_eq!(
        error.to_string(),
        "invalid request: PLAN is not supported on an exact space: its memories are read \
         through RECALL and QUERY_EXPLAIN"
    );
}
