//! Integration tests for `brain-core`'s public API.
//!
//! A smoke test that the public surface is reachable and behaves sanely.

use brain_core::nodes::{SourceContext, SourceContextParts};
use brain_core::{
    Edge, EdgeKind, EdgeOrigin, Error, Memory, MemoryId, MemoryKind, RequestId, Salience,
    SessionId, SpaceId, TxnId,
};

#[test]
fn public_types_construct() {
    let _ = SpaceId::new();
    let _ = SessionId::DEFAULT;
    let _ = SessionId(42);
    let _ = RequestId::new();
    let _ = TxnId::new();
    let _ = Salience::new(0.7);
    let _ = MemoryKind::Episodic;
    let _ = EdgeKind::Caused;
    let _ = EdgeOrigin::Explicit;
    assert!(SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        "hello",
    )
    .is_ok());
}

#[test]
fn memory_id_is_routable_after_packing() {
    let id = MemoryId::pack(3, 1234, 7);
    let decoded = MemoryId::from_be_bytes(id.to_be_bytes());
    assert_eq!(decoded, id);
    assert_eq!(decoded.namespace(), brain_core::NamespaceId::from(3));
    assert_eq!(decoded.slot(), 1234);
    assert_eq!(decoded.version(), 7);
}

#[test]
fn memory_can_be_constructed() {
    let m = Memory {
        id: MemoryId::pack(0, 1, 0),
        space: SpaceId::new(),
        session_id: SessionId(0),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        text: Some("hello".into()),
        ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
        last_accessed_at_unix_ms: 0,
        source_context: None,
    };
    assert_eq!(m.salience.raw(), 0.5);
    assert_eq!(m.text.as_deref(), Some("hello"));
    assert!(m.source_context.is_none());
}

#[test]
fn edges_carry_kind_and_endpoints() {
    let e = Edge {
        source: MemoryId::pack(0, 1, 0),
        target: MemoryId::pack(0, 2, 0),
        kind: EdgeKind::FollowedBy,
        weight: 1.0,
        origin: EdgeOrigin::Explicit,
        created_at_unix_nanos: 0,
    };
    assert_eq!(e.kind, EdgeKind::FollowedBy);
    assert_ne!(e.source, e.target);
}

#[test]
fn errors_render_as_strings() {
    let e: Error = Error::NotFound;
    assert_eq!(e.to_string(), "not found");
}
