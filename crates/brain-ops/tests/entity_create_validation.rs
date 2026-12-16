//! Entity creation request shape and the type registry of a published space.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_ops::{
    dispatch::authorize_native_request, handlers::entity::validate_entity_create_request,
    NativeSpaceRead, OpError,
};
use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::{EntityCreateRequest, EntityTypeListRequest};

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

struct MockDispatcher;

impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, byte) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*byte) / 255.0;
            }
            Ok(v)
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

fn create_request(entity_type_id: u32) -> EntityCreateRequest {
    EntityCreateRequest {
        entity_type_id,
        canonical_name: "Ghost Type Probe".to_string(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,
        act_as: None,
    }
}

#[test]
fn registered_type_is_available_for_entity_creation() {
    let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &["entities"]);
    let space = fixture.space("entities");
    let caller = fixture.caller(space, FULL);
    let request = create_request(1);
    authorize_native_request(&caller, &RequestBody::EntityCreate(request.clone())).unwrap();
    validate_entity_create_request(&request).unwrap();

    let list = NativeSpaceRead::prepare(
        &caller,
        RequestBody::EntityTypeList(EntityTypeListRequest { act_as: None }),
    )
    .unwrap();
    let resident = fixture.read(space);
    let response = resident
        .with_scoped_snapshot(
            |error| OpError::Internal(error.to_string()),
            |txn, scope| {
                list.read(
                    txn,
                    scope,
                    resident.identity(),
                    &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                )
            },
        )
        .unwrap();
    let ResponseBody::EntityTypeList(types) = response else {
        panic!("expected entity types, got {response:?}");
    };
    assert!(types
        .items
        .iter()
        .any(|item| item.entity_type_id == request.entity_type_id));
}
