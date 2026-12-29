//! Shard handles with no executor behind them, for tests outside `shard`.

use brain_core::ShardId;
use flume::Receiver;

use super::{ShardHandle, ShardRequest};

/// The receiving end of a detached handle's request channel. The channel
/// stays connected for as long as the inbox lives.
pub struct ShardInbox {
    rx: Receiver<ShardRequest>,
}

/// A handle for shard `shard_id` whose requests arrive at the returned inbox
/// instead of a running shard.
#[must_use]
pub fn detached_handle(shard_id: ShardId) -> (ShardHandle, ShardInbox) {
    let (tx, rx) = flume::unbounded::<ShardRequest>();
    (ShardHandle::new_for_test(shard_id, tx), ShardInbox { rx })
}

impl ShardInbox {
    /// Answers every orphaned-transaction sweep with zero aborted
    /// transactions, calling `on_sweep` once per sweep, until every handle
    /// is dropped. Any other request is dropped unanswered.
    pub async fn answer_orphan_sweeps(self, on_sweep: impl Fn()) {
        while let Ok(request) = self.rx.recv_async().await {
            if let ShardRequest::AbortOrphanedTxns { reply_tx, .. } = request {
                on_sweep();
                let _ = reply_tx.send_async(0).await;
            }
        }
    }
}
