use brain_db_sdk::wire::Opcode as SdkOpcode;
use brain_protocol::ops::memory::{ClaimValueWire, PathEdgeEvidenceWire};
use brain_protocol::{Opcode, RequestBody, ResponseBody};

use crate::harness::{Composition, Fact, Kind, Lab, Memory, Role, Setup, SPACE};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_native_sdk_seeds_hop_two_from_the_first_typed_edge() {
    let mut lab = Lab::boot(Setup::default()).await;
    let mut sources = Vec::new();
    for (from, sense, to) in [
        ("Module Axion", "couple", "Module Boson"),
        ("Module Boson", "occupy", "Cell Curie"),
        ("Module Boson", "inspect", "Cell Dirac"),
        ("Module Axion", "occupy", "Cell Euler"),
    ] {
        let text = format!("{from} {sense} {to}.");
        let definition = format!("A recorded {sense} relationship.");
        let roles = Composition::new()
            .name(from, Kind::Thing)
            .name(to, Kind::Thing)
            .fact(
                Fact::new(&text, sense, &definition)
                    .subject(Role::named(from, Kind::Thing))
                    .object(Role::named(to, Kind::Thing)),
            );
        sources.push(
            lab.write(&Memory::new(&text), &roles)
                .await
                .settled()
                .memory,
        );
    }

    let mut request = crate::harness::reads::recall_request(SPACE, "Module Axion couple occupy");
    request.include_graph = true;
    request.act_as = None;
    let sdk = lab.sdk_wire_client().await;
    let payload = crate::support_harness::operation_payload(&RequestBody::Recall(request), None);
    let frames = sdk.request(SdkOpcode::RecallReq, payload).await.unwrap();
    let frames: Vec<_> = frames
        .iter()
        .map(|frame| {
            ResponseBody::decode(
                Opcode::RecallResp,
                crate::support_harness::operation_response(&frame.payload),
            )
            .unwrap()
        })
        .collect();
    let paths: Vec<_> = frames
        .iter()
        .flat_map(|body| match body {
            ResponseBody::Recall(frame) => frame.paths.iter(),
            body => panic!("expected recall response, got {body:?}"),
        })
        .collect();
    let path = paths
        .iter()
        .find(|path| path.is_complete())
        .unwrap_or_else(|| panic!("{frames:?}"));
    let [first, second] = path.edges() else {
        panic!("expected two typed hops: {:?}", path.edges());
    };
    let ClaimValueWire::Entity { entity: via, .. } = &first.to else {
        panic!("first hop must bind an entity");
    };
    assert_eq!(via.id, second.from.id);
    assert_ne!(first.from.id, second.from.id);
    assert_eq!(first.memories[0].memory_id, sources[0]);
    assert_eq!(second.memories[0].memory_id, sources[1]);
    assert!(matches!(
        first.evidence,
        PathEdgeEvidenceWire::AssertionRelation(_)
    ));
    assert!(matches!(
        second.evidence,
        PathEdgeEvidenceWire::AssertionRelation(_)
    ));
    lab.stop().await;
}
