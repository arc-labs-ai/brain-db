use brain_server::machine::{configure_embed_passes, SHARD_BLOCKING_THREADS};

/// A forward pass holds one blocking lane until it finishes.
#[test]
fn the_embedder_is_bounded_by_the_pool_its_passes_run_in() {
    assert!(configure_embed_passes(SHARD_BLOCKING_THREADS));
    assert_eq!(
        brain_embed::passes::max_concurrent_passes(),
        SHARD_BLOCKING_THREADS,
    );
}
