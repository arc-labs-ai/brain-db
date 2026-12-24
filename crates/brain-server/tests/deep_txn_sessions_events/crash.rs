//! The child server an unclean-stop test kills. Started by
//! `fixture::Node::killed_after` with its directory and scenario in the
//! environment; run by hand it has nothing to do and passes at once.

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn child() {
    crate::fixture::child_main().await;
}
