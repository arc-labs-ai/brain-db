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
        act_as: None,
    })
}

/// Every verb an exact generation does not answer, with its refused
/// operation name and reason.
fn exact_space_refusals() -> Vec<(RequestBody, &'static str, ExactSpaceRefusalReason)> {
    use ExactSpaceRefusalReason as Reason;
    vec![
        (resolve(true), "ENTITY_RESOLVE", Reason::GraphEdit),
        (query_trace(), "QUERY_TRACE", Reason::NoGenerationReader),
        (
            RequestBody::AdminListMergeProposals(AdminListMergeProposalsRequest { limit: 1 }),
            "ADMIN_LIST_MERGE_PROPOSALS",
            Reason::NoGenerationRecord,
        ),
        (
            RequestBody::AdminApproveMerge(AdminApproveMergeRequest {
                proposal_id: [6; 16],
            }),
            "ADMIN_APPROVE_MERGE",
            Reason::NoGenerationRecord,
        ),
        (
            RequestBody::AdminRejectMerge(AdminRejectMergeRequest {
                proposal_id: [6; 16],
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
                source_context: None,
                text: String::new(),
                vector: Vec::new(),
                model_fingerprint: [0; 16],
                session_id: 0,
                kind: MemoryKindWire::Episodic,
                salience_hint: 0.0,
                edges: Vec::new(),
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
fn native_route_exact_caller_refuses_every_unsupported_verb() {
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
fn native_route_exact_refusal_has_its_own_code_and_no_server_detail() {
    let NativeRoute::Refused(refusal) = NativeRoute::of(query_trace(), EXACT) else {
        panic!("QUERY_TRACE is refused for an exact space");
    };
    let error = OpError::ExactSpaceUnsupported(refusal);
    assert_eq!(error.error_code(), ErrorCode::ExactSpaceUnsupported);
    assert_eq!(error.server_detail(), None);
    assert_eq!(
        error.to_string(),
        "invalid request: QUERY_TRACE is not supported on an exact space: its memories are read \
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
        NativeRoute::Catalog(body) => {
            assert_eq!(&body, sent);
            "catalog".into()
        }
        NativeRoute::Ingress => "ingress".into(),
        NativeRoute::SpaceRequired => "space-required".into(),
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
    use brain_protocol::envelope::{carries_envelope, RequestEnvelope};
    use brain_protocol::ops::receipt_lookup::{ReceiptLookupBy, ReceiptLookupRequest};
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
            let decode = || {
                let body = if carries_envelope(opcode) {
                    RequestEnvelope::decode_prefix(&bytes)?.1
                } else {
                    &bytes
                };
                RequestBody::decode(opcode, body)
            };
            decode().unwrap_or_else(|error| panic!("{}: {error:?}", case.name))
        })
        .chain([RequestBody::MemoryFeedback(
            MemoryFeedbackRequest::new(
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
        .chain([
            RequestBody::SpaceState(Default::default()),
            RequestBody::SpaceStatus(Default::default()),
            RequestBody::ReceiptLookup(ReceiptLookupRequest {
                by: ReceiptLookupBy::IdempotencyKey([1; 16]),
                act_as: None,
            }),
        ])
        .chain(lifecycle_requests().map(|(body, _, _)| body))
        .chain([
            RequestBody::MemoryGet(brain_protocol::MemoryGetRequest {
                memory_id: 1,
                act_as: None,
            }),
            RequestBody::MemorySimilar(brain_protocol::MemorySimilarRequest {
                memory_id: 1,
                limit: None,
                min_score: None,
                same_speaker: false,
                act_as: None,
            }),
            RequestBody::SessionGet(brain_protocol::SessionGetRequest {
                session_id: 1,
                act_as: None,
            }),
        ])
        .collect()
}

/// The route of every request form for an exact-space caller and for a
/// caller with no space.
const ROUTES: &[(&str, &str, &str)] = &[
    ("Encode", "owner:Encode", "space-required"),
    ("Encode+txn", "owner:Encode", "space-required"),
    ("Recall", "owner:Recall", "space-required"),
    ("SpaceState", "owner:SpaceState", "space-required"),
    ("SpaceStatus", "owner:SpaceStatus", "space-required"),
    ("ReceiptLookup", "owner:ReceiptLookup", "space-required"),
    ("MemoryInspect", "owner:MemoryInspect", "space-required"),
    ("MemoryHistory", "owner:MemoryHistory", "space-required"),
    ("MemoryRelated", "owner:MemoryRelated", "space-required"),
    ("MemorySupersede", "owner:MemorySupersede", "space-required"),
    ("Restore", "owner:Restore", "space-required"),
    ("Reextract", "owner:Reextract", "space-required"),
    ("MemoryGet", "owner:MemoryGet", "space-required"),
    ("MemorySimilar", "owner:MemorySimilar", "space-required"),
    ("SessionGet", "owner:SessionGet", "space-required"),
    ("MemoryFeedback", "owner:MemoryFeedback", "space-required"),
    ("QueryExplain", "owner:QueryExplain", "space-required"),
    ("SpaceCreate", "owner:SpaceCreate", "owner:SpaceCreate"),
    ("SpaceDelete", "owner:SpaceDelete", "space-required"),
    ("TxnBegin", "owner:TxnBegin", "space-required"),
    ("TxnCommit", "owner:TxnCommit", "space-required"),
    ("TxnAbort", "owner:TxnAbort", "space-required"),
    ("Forget", "owner:SingleOperation", "space-required"),
    ("Link", "owner:SingleOperation", "space-required"),
    ("Unlink", "owner:SingleOperation", "space-required"),
    ("Forget+txn", "transaction", "space-required"),
    ("Link+txn", "transaction", "space-required"),
    ("Unlink+txn", "transaction", "space-required"),
    ("StatementCreate", "owner:Claim", "space-required"),
    ("EntityCreate", "owner:Graph", "space-required"),
    ("RelationCreate", "owner:Graph", "space-required"),
    ("StatementSupersede", "owner:Edit", "space-required"),
    ("StatementTombstone", "owner:Edit", "space-required"),
    ("StatementRetract", "owner:Edit", "space-required"),
    ("StatementVoid", "owner:Edit", "space-required"),
    ("StatementResolveConflict", "owner:Edit", "space-required"),
    ("StatementRetier", "owner:Edit", "space-required"),
    ("EntityUpdate", "owner:Edit", "space-required"),
    ("EntityRename", "owner:Edit", "space-required"),
    ("EntityMerge", "owner:Edit", "space-required"),
    ("EntityUnmerge", "owner:Edit", "space-required"),
    ("EntityTombstone", "owner:Edit", "space-required"),
    ("RelationSupersede", "owner:Edit", "space-required"),
    ("RelationTombstone", "owner:Edit", "space-required"),
    ("EntityResolve", "owner:Read", "space-required"),
    (
        "EntityResolve+create",
        "refused:ENTITY_RESOLVE",
        "space-required",
    ),
    ("MemoryList", "owner:Read", "space-required"),
    ("MemorySpeakers", "owner:Read", "space-required"),
    ("StatementGet", "owner:Read", "space-required"),
    ("StatementHistory", "owner:Read", "space-required"),
    ("StatementList", "owner:Read", "space-required"),
    ("EntityGet", "owner:Read", "space-required"),
    ("EntityList", "owner:Read", "space-required"),
    ("EntityTypeList", "owner:Read", "space-required"),
    ("GraphFetch", "owner:Read", "space-required"),
    ("RelationGet", "owner:Read", "space-required"),
    ("RelationListFrom", "owner:Read", "space-required"),
    ("RelationListTo", "owner:Read", "space-required"),
    ("RelationTraverse", "owner:Read", "space-required"),
    ("SchemaGet", "owner:Read", "space-required"),
    ("SchemaList", "owner:Read", "space-required"),
    ("SessionList", "owner:Read", "space-required"),
    ("MaterializeProcedural", "owner:Read", "space-required"),
    ("SessionDelete", "owner:SessionDelete", "space-required"),
    ("GetCapabilities", "owner:Capabilities", "space-required"),
    ("SchemaUpload", "owner:Schema", "space-required"),
    ("SchemaValidate", "owner:Schema", "space-required"),
    ("SchemaReplace", "owner:Schema", "space-required"),
    ("SchemaDrop", "owner:Schema", "space-required"),
    (
        "EncodeVectorDirect",
        "refused:ENCODE_VECTOR_DIRECT",
        "space-required",
    ),
    ("SessionCreate", "owner:SessionCreate", "space-required"),
    ("Plan", "owner:Plan", "space-required"),
    ("Reason", "owner:Reason", "space-required"),
    ("QueryTrace", "refused:QUERY_TRACE", "space-required"),
    (
        "AdminListMergeProposals",
        "refused:ADMIN_LIST_MERGE_PROPOSALS",
        "space-required",
    ),
    (
        "AdminApproveMerge",
        "refused:ADMIN_APPROVE_MERGE",
        "space-required",
    ),
    (
        "AdminRejectMerge",
        "refused:ADMIN_REJECT_MERGE",
        "space-required",
    ),
    (
        "AdminListPendingContradictions",
        "refused:ADMIN_LIST_PENDING_CONTRADICTIONS",
        "space-required",
    ),
    ("Hello", "ingress", "ingress"),
    ("Auth", "ingress", "ingress"),
    ("Ping", "ingress", "ingress"),
    ("ClientPong", "ingress", "ingress"),
    ("Bye", "ingress", "ingress"),
    ("Subscribe", "ingress", "space-required"),
    ("Unsubscribe", "ingress", "space-required"),
    ("CancelStream", "ingress", "ingress"),
    ("ExtractorList", "catalog", "catalog"),
    ("SpaceList", "catalog", "catalog"),
    ("LlmCredentialPut", "catalog", "catalog"),
    ("LlmCredentialGet", "catalog", "catalog"),
    ("LlmCredentialDelete", "catalog", "catalog"),
    ("LlmCredentialVerify", "catalog", "catalog"),
    ("EmbedCredentialPut", "catalog", "catalog"),
    ("EmbedCredentialGet", "catalog", "catalog"),
    ("EmbedCredentialDelete", "catalog", "catalog"),
];

/// Every request opcode, through every form its route depends on, takes the
/// route of its row for an exact-space caller and for a caller with no space.
#[test]
fn native_route_every_request_kind_takes_its_route_for_both_callers() {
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

#[test]
fn native_route_authorization_precedes_space_refusals() {
    use brain_metadata::api_keys::bits;
    let RequestBody::Plan(plan_request) = plan() else {
        unreachable!();
    };
    let RequestBody::Reason(reason_request) = reason() else {
        unreachable!();
    };
    for (request, owner) in [
        (plan(), OwnerRequest::Plan(plan_request)),
        (reason(), OwnerRequest::Reason(reason_request)),
    ] {
        for (space, expected) in [
            (SpaceId::NIL, NativeRoute::SpaceRequired),
            (EXACT, NativeRoute::Owner(owner)),
        ] {
            let denied = RequestCaller::from_scope(space, [1; 16], [2; 16], "acme".into(), 0);
            assert!(matches!(
                NativeRoute::for_caller(request.clone(), &denied),
                Err(OpError::Unauthorized(_))
            ));

            let allowed =
                RequestCaller::from_scope(space, [1; 16], [2; 16], "acme".into(), bits::RECALL);
            assert_eq!(
                NativeRoute::for_caller(request.clone(), &allowed).unwrap(),
                expected
            );
        }
    }
}

#[test]
fn session_create_routes_to_space_owner() {
    let request = SessionCreateRequest {
        session_id: 9,
        title: Some("explicit".into()),
        act_as: None,
    };
    assert!(matches!(
        NativeRoute::of(RequestBody::SessionCreate(request.clone()), EXACT),
        NativeRoute::Owner(OwnerRequest::SessionCreate(routed)) if routed == request
    ));
    assert!(matches!(
        NativeRoute::of(RequestBody::SessionCreate(request), SpaceId::NIL),
        NativeRoute::SpaceRequired
    ));
}

fn lifecycle_requests() -> [(RequestBody, u32, &'static str); 5] {
    use brain_metadata::api_keys::bits;
    let memory_id = 1;
    [
        (
            RequestBody::MemoryHistory(MemoryHistoryRequest {
                memory_id,
                limit: 10,
                cursor: Vec::new(),
                act_as: None,
            }),
            bits::RECALL,
            "MEMORY_HISTORY",
        ),
        (
            RequestBody::MemoryRelated(MemoryRelatedRequest {
                memory_id,
                limit: 10,
                group: None,
                cursor: Vec::new(),
                act_as: None,
            }),
            bits::RECALL,
            "MEMORY_RELATED",
        ),
        (
            RequestBody::MemorySupersede(MemorySupersedeRequest {
                memory_id,
                text: "replacement".into(),
                session_id: 0,
                source_context: None,
                act_as: None,
            }),
            bits::ENCODE | bits::FORGET,
            "MEMORY_SUPERSEDE",
        ),
        (
            RequestBody::Restore(RestoreRequest {
                memory_id,
                act_as: None,
            }),
            bits::FORGET,
            "RESTORE",
        ),
        (
            RequestBody::Reextract(ReextractRequest {
                memory_id,
                act_as: None,
            }),
            bits::ENCODE,
            "REEXTRACT",
        ),
    ]
}

#[test]
fn memories_lifecycle_scope() {
    use brain_metadata::api_keys::bits;

    for (request, required, operation) in lifecycle_requests() {
        let caller = |space, grants| {
            RequestCaller::from_scope(space, [1; 16], [2; 16], "acme".into(), grants)
        };

        for grant in [bits::RECALL, bits::FORGET, bits::ENCODE] {
            if required & grant != 0 {
                let denied = caller(EXACT, bits::FULL & !grant);
                assert!(
                    matches!(
                        NativeRoute::for_caller(request.clone(), &denied),
                        Err(OpError::Unauthorized(message))
                            if message == format!("API key lacks permission: {operation}")
                    ),
                    "{operation} accepted a caller without grant {grant:#x}"
                );
            }
        }

        let unscoped = caller(SpaceId::NIL, required);
        for unscoped in [unscoped.clone(), unscoped.delegated(None)] {
            assert_eq!(
                NativeRoute::for_caller(request.clone(), &unscoped).unwrap(),
                NativeRoute::SpaceRequired,
                "{operation}"
            );
        }
        let allowed = caller(EXACT, required);
        let missing_subject = allowed.clone().delegated(None);
        let route = NativeRoute::for_caller(request.clone(), &allowed).unwrap();
        let expected = match request.clone() {
            RequestBody::MemoryHistory(payload) => OwnerRequest::MemoryHistory(payload),
            RequestBody::MemoryRelated(payload) => OwnerRequest::MemoryRelated(payload),
            RequestBody::MemorySupersede(payload) => OwnerRequest::MemorySupersede(payload),
            RequestBody::Restore(payload) => OwnerRequest::Restore(payload),
            RequestBody::Reextract(payload) => OwnerRequest::Reextract(payload),
            _ => unreachable!(),
        };
        assert_eq!(route, NativeRoute::Owner(expected), "{operation}");
        let delegated = allowed.clone().delegated(allowed.mention_subject());
        assert_eq!(
            NativeRoute::for_caller(request.clone(), &delegated).unwrap(),
            route,
            "{operation} with a delegated subject"
        );

        let delegated = NativeRoute::for_caller(request, &missing_subject);
        if required == bits::RECALL {
            assert_eq!(delegated.unwrap(), route, "{operation}");
        } else {
            assert!(
                matches!(
                    delegated,
                    Err(OpError::InvalidField { field, .. }) if field == "subject"
                ),
                "{operation} without a delegated subject"
            );
        }
    }
}
