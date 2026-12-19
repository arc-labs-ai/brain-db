use std::sync::Arc;
use std::time::Instant;

use brain_core::nodes::assertion_derivation::{
    AssertionSchema, ComposeLimits, DerivationAttemptContext, DerivationGeneration, DerivationKey,
    SchemaGenerationId, SchemaViewLimits,
};
use brain_core::{MemoryId, MemoryKind, SessionId};
use brain_extractors::framework::assertion_stages::{
    ComposeInput, ComposeStageLimits, DetectInput, DetectLimits,
};
use brain_workers::workers::{
    SpaceDerivationInput, SpaceDerivationMember, SpaceDerivationPortError,
};

#[test]
fn a_missing_contributor_refuses_the_typed_derivation_member() {
    let memory = MemoryId::pack(7, 1, 0);
    let schema = Arc::new(
        AssertionSchema::new(
            SchemaGenerationId::from_bytes([9; 32]),
            Box::default(),
            Box::default(),
            SchemaViewLimits {
                max_entries: 0,
                max_text_bytes: 0,
            },
        )
        .unwrap(),
    );
    let key = DerivationKey::new(memory, DerivationGeneration::new(1).unwrap()).unwrap();
    let attempt = DerivationAttemptContext::new(
        key,
        1,
        None,
        brain_core::nodes::IngestedAt::from_commit_clock(0),
        schema,
    )
    .unwrap();
    let input = SpaceDerivationInput::new(
        attempt,
        "A conversation turn".into(),
        "test".into(),
        SessionId(0),
        MemoryKind::Episodic,
        None,
    );
    let attempt = input.attempt().unwrap();
    let deadline = Instant::now();
    let findings = DetectInput {
        memory_id: input.memory_id(),
        text: input.text(),
        schema: attempt.schema(),
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 1,
        },
    }
    .complete(Vec::new())
    .unwrap();
    let composed = ComposeInput::new(
        input.text(),
        brain_extractors::framework::assertion_stages::MemoryOrigin::of_attempt(attempt),
        &findings,
        attempt.schema(),
        deadline,
        ComposeStageLimits {
            max_document_bytes: 1,
            candidates: ComposeLimits {
                max_candidates: 1,
                max_roles: 1,
            },
        },
    )
    .unwrap()
    .complete(0, Vec::new())
    .unwrap();

    assert!(matches!(
        SpaceDerivationMember::new(&input, findings, composed),
        Err(SpaceDerivationPortError::MissingContributor { memory_id })
            if memory_id == u128::from(memory)
    ));
}
