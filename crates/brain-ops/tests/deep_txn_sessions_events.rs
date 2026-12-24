//! The transaction store's answer to a TXN_BEGIN that names an id it already
//! holds, driven through `TxnStore::with_clock` so the 30 s terminal retention
//! is crossed without waiting.
//!
//! The file proves:
//!
//! - **reuse**: a BEGIN that answers success always leaves an Active
//!   transaction behind it, so the next ENCODE in that id is admitted. This
//!   holds for an id that was aborted or idled out and is still inside the
//!   retention window, and for one whose retention has ended.
//!
//! Run alone: `cargo test -p brain-ops --test deep_txn_sessions_events`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{MemoryId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_ops::clock::TxnClock;
use brain_ops::handlers::encode::ValidatedNativeEncode;
use brain_ops::handlers::txn::{begin_scoped, TxnAuthority};
use brain_ops::test_support::run_in_glommio;
use brain_ops::{OpError, RequestCaller, TxnStore};
use brain_protocol::envelope::request::{EncodeRequest, TxnBeginRequest};
use brain_protocol::envelope::response::TxnBeginResponse;

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

const CONNECTION: [u8; 16] = [0xC1; 16];
/// Longer than the store's 30 s terminal retention.
const PAST_RETENTION: Duration = Duration::from_secs(31);

struct Clock {
    now: std::sync::Mutex<Instant>,
    unix: std::sync::atomic::AtomicU64,
}

impl Clock {
    fn advance(&self, by: Duration) {
        *self.now.lock().expect("clock") += by;
        self.unix.fetch_add(
            u64::try_from(by.as_nanos()).expect("small step"),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

impl TxnClock for Clock {
    fn monotonic_now(&self) -> Instant {
        *self.now.lock().expect("clock")
    }
    fn unix_nanos(&self) -> u64 {
        self.unix.load(std::sync::atomic::Ordering::Relaxed)
    }
}

struct ByteEmbedder;

impl Dispatcher for ByteEmbedder {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut vector = [0.0f32; VECTOR_DIM];
            for (at, byte) in text.as_bytes().iter().enumerate() {
                vector[at % VECTOR_DIM] += f32::from(*byte) / 255.0;
            }
            Ok(vector)
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for text in texts {
                out.push(self.embed(text).await?);
            }
            Ok(out)
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xD7; 16]
    }
}

struct Store {
    published: PublishedSpace,
    space: SpaceId,
    store: Arc<TxnStore>,
    clock: Arc<Clock>,
}

impl Store {
    fn new() -> Self {
        let clock = Arc::new(Clock {
            now: std::sync::Mutex::new(Instant::now()),
            unix: std::sync::atomic::AtomicU64::new(1_000_000_000_000),
        });
        let published = PublishedSpace::new(Arc::new(ByteEmbedder), &["deep-txn"]);
        let space = published.space("deep-txn");
        let store = Arc::new(TxnStore::with_clock(clock.clone()));
        Self {
            published,
            space,
            store,
            clock,
        }
    }

    fn caller(&self) -> RequestCaller {
        self.published
            .caller(self.space, FULL)
            .with_session_id(CONNECTION)
    }

    fn authority(&self) -> TxnAuthority {
        let caller = self.caller();
        TxnAuthority::new(
            self.published.read(self.space).identity(),
            self.published.namespace(),
            self.space,
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            caller.connection_id,
        )
        .expect("transaction authority")
    }

    fn begin(&self, txn: [u8; 16], timeout: u32) -> Result<TxnBeginResponse, OpError> {
        begin_scoped(
            TxnBeginRequest {
                txn_id: txn,
                timeout_seconds: timeout,
                act_as: None,
            },
            self.authority(),
            &self.store,
        )
    }

    /// Buffer one ENCODE of `text` in `txn` under the slot `slot`.
    async fn encode(&self, txn: [u8; 16], slot: u64, text: &str) -> Result<u128, OpError> {
        let caller = self.caller();
        let authority = self.authority();
        let mut request_id = [0xE5; 16];
        request_id[8..].copy_from_slice(&slot.to_be_bytes());
        let prepared = ValidatedNativeEncode::new(
            EncodeRequest {
                text: text.into(),
                session_id: 42,
                txn_id: Some(txn),
                source_context: None,
                act_as: None,
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            },
            &caller.with_operation_key(request_id),
            &self.published.context().planner_ctx,
        )?
        .prepare(
            self.published.namespace(),
            authority.identity(),
            Arc::new(ByteEmbedder),
        )?;
        let vector = prepared.embed(brain_ops::WriteEmbedHedge::Off).await?;
        let id = MemoryId::pack(self.published.namespace().raw(), slot, 1);
        let buffered = prepared.into_buffered_encode(id, vector, self.clock.unix_nanos())?;
        self.store
            .admit_scoped_encode(txn, &authority, buffered)
            .map(Into::into)
    }
}

mod reuse {
    use super::*;

    /// A BEGIN that answers success must leave `txn` Active: an ENCODE in it
    /// is admitted.
    async fn assert_begin_opens(store: &Store, txn: [u8; 16], slot: u64) {
        if store.begin(txn, 60).is_ok() {
            let admitted = store.encode(txn, slot, "written after the re-begin").await;
            assert!(
                admitted.is_ok(),
                "a BEGIN that succeeded must leave an open transaction: {admitted:?}"
            );
        }
    }

    #[test]
    fn a_begin_on_an_aborted_id_inside_the_retention_opens_a_live_transaction() {
        run_in_glommio(|| async {
            let store = Store::new();
            let txn = [0x31; 16];
            store.begin(txn, 60).expect("first BEGIN");
            store
                .encode(txn, 1, "discarded with the abort")
                .await
                .expect("buffered ENCODE");
            let aborted = store
                .store
                .abort_scoped(txn, &store.authority())
                .expect("ABORT");
            assert_eq!(aborted.operations_discarded, 1);
            store.clock.advance(Duration::from_secs(1));
            assert_begin_opens(&store, txn, 2).await;
        })
    }

    #[test]
    fn a_begin_on_an_expired_id_inside_the_retention_opens_a_live_transaction() {
        run_in_glommio(|| async {
            let store = Store::new();
            let txn = [0x32; 16];
            store.begin(txn, 1).expect("first BEGIN");
            store
                .encode(txn, 1, "lost to the idle window")
                .await
                .expect("buffered ENCODE");
            store.clock.advance(Duration::from_secs(2));
            let expired = store.encode(txn, 2, "after the window").await;
            assert!(
                matches!(expired, Err(OpError::TxnExpired)),
                "the idle window closed the transaction: {expired:?}"
            );
            assert_begin_opens(&store, txn, 3).await;
        })
    }

    #[test]
    fn a_begin_on_an_aborted_id_past_the_retention_opens_a_fresh_empty_transaction() {
        run_in_glommio(|| async {
            let store = Store::new();
            let txn = [0x33; 16];
            let first = store.begin(txn, 60).expect("first BEGIN");
            store
                .encode(txn, 1, "discarded with the abort")
                .await
                .expect("buffered ENCODE");
            store
                .store
                .abort_scoped(txn, &store.authority())
                .expect("ABORT");
            store.clock.advance(PAST_RETENTION);
            let second = store.begin(txn, 60).expect("BEGIN after the retention");
            assert!(
                second.started_at_unix_nanos > first.started_at_unix_nanos,
                "a fresh admission carries its own start: {first:?} then {second:?}"
            );
            store
                .encode(txn, 2, "the fresh transaction's only member")
                .await
                .expect("the fresh transaction admits an ENCODE");
            store
                .store
                .with_scoped_buffer(txn, &store.authority(), |buffer| {
                    let texts: Vec<String> = buffer
                        .ordered_operations()?
                        .iter()
                        .filter_map(|operation| match operation {
                            brain_ops::handlers::txn::TxnBufferOperation::Encode(encode) => {
                                Some(encode.text.clone())
                            }
                            _ => None,
                        })
                        .collect();
                    assert_eq!(texts, ["the fresh transaction's only member"]);
                    Ok(())
                })
                .expect("read the fresh buffer");
        })
    }
}
