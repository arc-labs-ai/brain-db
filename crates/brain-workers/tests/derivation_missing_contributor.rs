use brain_core::{MemoryId, MemoryKind, SessionId};
use brain_workers::workers::{
    plan_space_graph, SpaceDerivationInput, SpaceDerivationPortError, SpaceVocabulary,
};

#[test]
fn a_missing_contributor_refuses_graph_planning() {
    let memory = MemoryId::pack(0, 1, 0);
    let input = SpaceDerivationInput::new(
        memory,
        "A conversation turn".into(),
        "test".into(),
        SessionId(0),
        MemoryKind::Episodic,
        None,
        0,
        None,
    );

    assert!(matches!(
        plan_space_graph(&input, &[], &SpaceVocabulary::default()),
        Err(SpaceDerivationPortError::MissingContributor { memory_id })
            if memory_id == u128::from(memory)
    ));
}
