use brain_protocol::ops::admin::*;
use brain_protocol::{Opcode, RequestBody, ResponseBody};

#[test]
fn surviving_admin_wire_ops_round_trip() {
    let cases = [
        (
            RequestBody::AdminListMergeProposals(AdminListMergeProposalsRequest { limit: 10 }),
            ResponseBody::AdminListMergeProposals(AdminListMergeProposalsResponse {
                proposals: vec![],
            }),
            0x0170,
            0x01F0,
        ),
        (
            RequestBody::AdminApproveMerge(AdminApproveMergeRequest {
                proposal_id: [1; 16],
                request_id: [2; 16],
            }),
            ResponseBody::AdminApproveMerge(AdminApproveMergeResponse {
                proposal_id: [1; 16],
                audit_id: [3; 16],
            }),
            0x0171,
            0x01F1,
        ),
        (
            RequestBody::AdminRejectMerge(AdminRejectMergeRequest {
                proposal_id: [4; 16],
                request_id: [5; 16],
            }),
            ResponseBody::AdminRejectMerge(AdminRejectMergeResponse {
                proposal_id: [4; 16],
            }),
            0x0172,
            0x01F2,
        ),
        (
            RequestBody::AdminListPendingContradictions(AdminListPendingContradictionsRequest {
                limit: 20,
            }),
            ResponseBody::AdminListPendingContradictions(AdminListPendingContradictionsResponse {
                contradictions: vec![],
            }),
            0x0178,
            0x01F8,
        ),
    ];

    for (request, response, request_id, response_id) in cases {
        let request_opcode = Opcode::from_u16(request_id).unwrap();
        let response_opcode = Opcode::from_u16(response_id).unwrap();
        assert_eq!(request.opcode(), request_opcode);
        assert_eq!(response.opcode(), response_opcode);
        assert!(request_opcode.is_admin());
        assert!(response_opcode.is_admin());
        assert_eq!(
            RequestBody::decode(request_opcode, &request.encode()).unwrap(),
            request,
        );
        assert_eq!(
            ResponseBody::decode(response_opcode, &response.encode()).unwrap(),
            response,
        );
    }
}
