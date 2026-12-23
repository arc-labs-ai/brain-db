use brain_server::machine::{configure_embed_passes, shard_pool_width};

/// A forward pass holds one blocking lane until it finishes.
#[test]
fn the_embedder_is_bounded_by_the_pool_its_passes_run_in() {
    let lanes = shard_pool_width(brain_core::bounds::active());
    assert!(configure_embed_passes(lanes));
    assert_eq!(brain_embed::passes::max_concurrent_passes(), lanes);
}
