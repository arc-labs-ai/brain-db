use std::collections::{BTreeMap, BTreeSet};

use super::*;
use brain_protocol::envelope::request::*;
use brain_protocol::Opcode;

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
        (resolve(true), "ENTITY_RESOLVE", Reason::GraphEdit),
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
            RequestBody::EncodeVectorDirect(EncodeVectorDirectRequest {
                text: String::new(),
                vector: Vec::new(),
                model_fingerprint: [0; 16],
                session_id: 0,
                kind: MemoryKindWire::Episodic,
                salience_hint: 0.0,
                edges: Vec::new(),
                request_id: [9; 16],
                txn_id: None,
                deduplicate: false,
                act_as: None,
            }),
            "ENCODE_VECTOR_DIRECT",
            Reason::NamespaceStore,
        ),
    ]
}

#[test]
fn exact_caller_refuses_every_unrouted_verb() {
    for (body, operation, reason) in exact_space_refusals() {
        let NativeRoute::Refused(refusal) = NativeRoute::of(body, EXACT) else {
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
fn refusal_is_an_invalid_request_with_no_server_detail() {
    let NativeRoute::Refused(refusal) = NativeRoute::of(plan(), EXACT) else {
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

/// The variant name of a value's `Debug` form: `Encode` for
/// `Encode(EncodeRequest { .. })`.
fn variant(value: &impl std::fmt::Debug) -> String {
    let debug = format!("{value:?}");
    debug
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .unwrap_or_default()
        .to_owned()
}

/// Where a route sends a request, as one comparable label. A route that
/// carries the whole request on must carry it unchanged.
fn label(route: NativeRoute, sent: &RequestBody) -> String {
    match route {
        NativeRoute::Owner(owner) => {
            if let OwnerRequest::SingleOperation(body)
            | OwnerRequest::Claim(body)
            | OwnerRequest::Graph(body)
            | OwnerRequest::Edit(body)
            | OwnerRequest::Schema(body)
            | OwnerRequest::Read(body) = &owner
            {
                assert_eq!(body, sent);
            }
            format!("owner:{}", variant(&owner))
        }
        NativeRoute::Transaction(body) => {
            assert_eq!(&body, sent);
            "transaction".into()
        }
        NativeRoute::Namespace(body) => {
            assert_eq!(&body, sent);
            "namespace".into()
        }
        NativeRoute::Refused(refusal) => format!("refused:{}", refusal.operation()),
    }
}

/// Each form a request's route depends on: FORGET, LINK, UNLINK and ENCODE
/// outside and inside a transaction, ENTITY_RESOLVE without and with
/// `allow_create`.
fn forms(body: RequestBody) -> Vec<(String, RequestBody)> {
    let name = variant(&body);
    let txn = Some([0x5a; 16]);
    match body {
        RequestBody::Forget(request) => vec![
            (
                name.clone(),
                RequestBody::Forget(ForgetRequest {
                    txn_id: None,
                    ..request.clone()
                }),
            ),
            (
                format!("{name}+txn"),
                RequestBody::Forget(ForgetRequest {
                    txn_id: txn,
                    ..request
                }),
            ),
        ],
        RequestBody::Link(request) => vec![
            (
                name.clone(),
                RequestBody::Link(LinkRequest {
                    txn_id: None,
                    ..request.clone()
                }),
            ),
            (
                format!("{name}+txn"),
                RequestBody::Link(LinkRequest {
                    txn_id: txn,
                    ..request
                }),
            ),
        ],
        RequestBody::Unlink(request) => vec![
            (
                name.clone(),
                RequestBody::Unlink(UnlinkRequest {
                    txn_id: None,
                    ..request.clone()
                }),
            ),
            (
                format!("{name}+txn"),
                RequestBody::Unlink(UnlinkRequest {
                    txn_id: txn,
                    ..request
                }),
            ),
        ],
        RequestBody::Encode(request) => vec![
            (
                name.clone(),
                RequestBody::Encode(EncodeRequest {
                    txn_id: None,
                    ..request.clone()
                }),
            ),
            (
                format!("{name}+txn"),
                RequestBody::Encode(EncodeRequest {
                    txn_id: txn,
                    ..request
                }),
            ),
        ],
        RequestBody::EntityResolve(request) => vec![
            (
                name.clone(),
                RequestBody::EntityResolve(EntityResolveRequest {
                    allow_create: false,
                    ..request.clone()
                }),
            ),
            (
                format!("{name}+create"),
                RequestBody::EntityResolve(EntityResolveRequest {
                    allow_create: true,
                    ..request
                }),
            ),
        ],
        other => vec![(name, other)],
    }
}

/// Every request of the wire conformance corpus, decoded, and one of each
/// request kind the corpus holds none of.
fn corpus_requests() -> Vec<RequestBody> {
    #[derive(serde::Deserialize)]
    struct Case {
        name: String,
        opcode: String,
        kind: String,
    }
    let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../brain-protocol/tests/conformance/corpus");
    let index: Vec<Case> =
        serde_json::from_slice(&std::fs::read(corpus.join("index.json")).unwrap()).unwrap();
    index
        .into_iter()
        .filter(|case| case.kind == "request")
        .map(|case| {
            let code = u16::from_str_radix(case.opcode.trim_start_matches("0x"), 16).unwrap();
            let opcode = Opcode::from_u16(code).unwrap();
            let bytes = std::fs::read(corpus.join(format!("{}.bin", case.name))).unwrap();
            RequestBody::decode(opcode, &bytes)
                .unwrap_or_else(|error| panic!("{}: {error:?}", case.name))
        })
        .chain([RequestBody::MemoryFeedback(
            MemoryFeedbackRequest::new(
                [1; 16],
                None,
                vec![MemoryFeedbackItem {
                    memory_id: 1,
                    verdict: FeedbackVerdictWire::Used,
                    statement_id: None,
                }],
                None,
            )
            .unwrap(),
        )])
        .collect()
}

/// The route of every request form for an exact-space caller and for a
/// caller with no space.
const ROUTES: &[(&str, &str, &str)] = &[
    ("Encode", "owner:Encode", "owner:Encode"),
    ("Encode+txn", "owner:Encode", "owner:Encode"),
    ("Recall", "owner:Recall", "owner:Recall"),
    (
        "MemoryInspect",
        "owner:MemoryInspect",
        "owner:MemoryInspect",
    ),
    (
        "MemoryFeedback",
        "owner:MemoryFeedback",
        "owner:MemoryFeedback",
    ),
    ("QueryExplain", "owner:QueryExplain", "owner:QueryExplain"),
    ("SpaceCreate", "owner:SpaceCreate", "owner:SpaceCreate"),
    ("SpaceDelete", "owner:SpaceDelete", "owner:SpaceDelete"),
    ("TxnBegin", "owner:TxnBegin", "owner:TxnBegin"),
    ("TxnCommit", "owner:TxnCommit", "owner:TxnCommit"),
    ("TxnAbort", "owner:TxnAbort", "owner:TxnAbort"),
    ("Forget", "owner:SingleOperation", "owner:SingleOperation"),
    ("Link", "owner:SingleOperation", "owner:SingleOperation"),
    ("Unlink", "owner:SingleOperation", "owner:SingleOperation"),
    ("Forget+txn", "transaction", "transaction"),
    ("Link+txn", "transaction", "transaction"),
    ("Unlink+txn", "transaction", "transaction"),
    ("StatementCreate", "owner:Claim", "owner:Claim"),
    ("EntityCreate", "owner:Graph", "owner:Graph"),
    ("RelationCreate", "owner:Graph", "owner:Graph"),
    ("StatementSupersede", "owner:Edit", "owner:Edit"),
    ("StatementTombstone", "owner:Edit", "owner:Edit"),
    ("StatementRetract", "owner:Edit", "owner:Edit"),
    ("StatementVoid", "owner:Edit", "owner:Edit"),
    ("StatementResolveConflict", "owner:Edit", "owner:Edit"),
    ("StatementRetier", "owner:Edit", "owner:Edit"),
    ("EntityUpdate", "owner:Edit", "owner:Edit"),
    ("EntityRename", "owner:Edit", "owner:Edit"),
    ("EntityMerge", "owner:Edit", "owner:Edit"),
    ("EntityUnmerge", "owner:Edit", "owner:Edit"),
    ("EntityTombstone", "owner:Edit", "owner:Edit"),
    ("RelationSupersede", "owner:Edit", "owner:Edit"),
    ("RelationTombstone", "owner:Edit", "owner:Edit"),
    ("EntityResolve", "owner:Read", "owner:Read"),
    (
        "EntityResolve+create",
        "refused:ENTITY_RESOLVE",
        "owner:Read",
    ),
    ("MemoryList", "owner:Read", "owner:Read"),
    ("StatementGet", "owner:Read", "owner:Read"),
    ("StatementHistory", "owner:Read", "owner:Read"),
    ("StatementList", "owner:Read", "owner:Read"),
    ("EntityGet", "owner:Read", "owner:Read"),
    ("EntityList", "owner:Read", "owner:Read"),
    ("EntityTypeList", "owner:Read", "owner:Read"),
    ("GraphFetch", "owner:Read", "owner:Read"),
    ("RelationGet", "owner:Read", "owner:Read"),
    ("RelationListFrom", "owner:Read", "owner:Read"),
    ("RelationListTo", "owner:Read", "owner:Read"),
    ("RelationTraverse", "owner:Read", "owner:Read"),
    ("SchemaGet", "owner:Read", "owner:Read"),
    ("SchemaList", "owner:Read", "owner:Read"),
    ("SessionList", "owner:Read", "namespace"),
    ("MaterializeProcedural", "owner:Read", "namespace"),
    ("SessionDelete", "owner:SessionDelete", "namespace"),
    ("GetCapabilities", "owner:Capabilities", "namespace"),
    ("SchemaUpload", "owner:Schema", "namespace"),
    ("SchemaValidate", "owner:Schema", "namespace"),
    ("SchemaReplace", "owner:Schema", "namespace"),
    ("SchemaDrop", "owner:Schema", "namespace"),
    (
        "EncodeVectorDirect",
        "refused:ENCODE_VECTOR_DIRECT",
        "namespace",
    ),
    ("SessionCreate", "refused:SESSION_CREATE", "namespace"),
    ("Plan", "refused:PLAN", "namespace"),
    ("Reason", "refused:REASON", "namespace"),
    ("QueryTrace", "refused:QUERY_TRACE", "namespace"),
    (
        "AdminListMergeProposals",
        "refused:ADMIN_LIST_MERGE_PROPOSALS",
        "namespace",
    ),
    (
        "AdminApproveMerge",
        "refused:ADMIN_APPROVE_MERGE",
        "namespace",
    ),
    (
        "AdminRejectMerge",
        "refused:ADMIN_REJECT_MERGE",
        "namespace",
    ),
    (
        "AdminListPendingContradictions",
        "refused:ADMIN_LIST_PENDING_CONTRADICTIONS",
        "namespace",
    ),
    ("Hello", "namespace", "namespace"),
    ("Auth", "namespace", "namespace"),
    ("Ping", "namespace", "namespace"),
    ("ClientPong", "namespace", "namespace"),
    ("Bye", "namespace", "namespace"),
    ("Subscribe", "namespace", "namespace"),
    ("Unsubscribe", "namespace", "namespace"),
    ("CancelStream", "namespace", "namespace"),
    ("ExtractorList", "namespace", "namespace"),
    ("SpaceList", "namespace", "namespace"),
    ("LlmCredentialPut", "namespace", "namespace"),
    ("LlmCredentialGet", "namespace", "namespace"),
    ("LlmCredentialDelete", "namespace", "namespace"),
    ("LlmCredentialVerify", "namespace", "namespace"),
    ("EmbedCredentialPut", "namespace", "namespace"),
    ("EmbedCredentialGet", "namespace", "namespace"),
    ("EmbedCredentialDelete", "namespace", "namespace"),
];

/// Every request opcode, through every form its route depends on, takes the
/// route of its row for an exact-space caller and for a caller with no space.
#[test]
fn every_request_kind_takes_its_route_for_both_callers() {
    let expected: BTreeMap<&str, (&str, &str)> = ROUTES
        .iter()
        .map(|&(form, exact, nil)| (form, (exact, nil)))
        .collect();
    assert_eq!(expected.len(), ROUTES.len(), "one row per form");
    let mut seen_forms = BTreeSet::new();
    let mut seen_opcodes = BTreeSet::new();
    for body in corpus_requests() {
        seen_opcodes.insert(body.opcode().as_u16());
        for (form, body) in forms(body) {
            let (exact, nil) = expected
                .get(form.as_str())
                .unwrap_or_else(|| panic!("{form} has no route row"));
            assert_eq!(
                label(NativeRoute::of(body.clone(), EXACT), &body),
                *exact,
                "{form} exact"
            );
            assert_eq!(
                label(NativeRoute::of(body.clone(), SpaceId::NIL), &body),
                *nil,
                "{form} with no space"
            );
            seen_forms.insert(form);
        }
    }
    let rows: BTreeSet<String> = expected.keys().map(|form| (*form).to_owned()).collect();
    assert_eq!(
        seen_forms, rows,
        "every row is exercised by a corpus request"
    );
    let request_opcodes: BTreeSet<u16> = (0..=u16::MAX)
        .filter_map(|code| Opcode::from_u16(code).ok())
        .filter(|opcode| opcode.is_request())
        .map(Opcode::as_u16)
        .collect();
    assert_eq!(
        seen_opcodes, request_opcodes,
        "the corpus holds a request of every request opcode"
    );
}

/// A caller with no space has no generation to mint into: its creating
/// ENTITY_RESOLVE goes to the owner, which refuses a caller with no space,
/// and never to the namespace store.
#[test]
fn a_creating_entity_resolve_with_no_space_is_not_an_exact_space_refusal() {
    let body = resolve(true);
    assert_eq!(
        NativeRoute::of(body.clone(), SpaceId::NIL),
        NativeRoute::Owner(OwnerRequest::Read(body))
    );
}
