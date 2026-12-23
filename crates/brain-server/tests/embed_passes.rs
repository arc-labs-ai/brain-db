use brain_server::machine::configure_embed_passes;

/// A forward pass holds one blocking lane until it finishes, so the embedder
/// admits as many as the lanes a shard's pool always keeps.
#[test]
fn the_embedder_is_bounded_by_the_lanes_its_passes_always_have() {
    let lanes = brain_core::bounds::active().blocking_lanes_min;
    assert!(configure_embed_passes(lanes));
    assert_eq!(brain_embed::passes::max_concurrent_passes(), lanes);
}
