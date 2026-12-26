//! The write-path embed window isolates tenants' collector slots.
//!
//! Guarantees this file proves, through the public
//! [`brain_ops::embedding::embed_batched_reactor_safe`]:
//! - **Slot isolation:** while tenant B's dispatcher is at its
//!   `max_concurrent_passes` bound with its pass paused, tenant A's request
//!   starts its own collector at once and is answered without waiting for B.
//! - **No riding along:** B's queued texts never travel in A's batch, and A's
//!   never in B's, even though both dispatchers report one model fingerprint.
//! - **The remainder is answered:** B's request queued behind its own bound is
//!   collected by B's next pass once the first returns, and every requester
//!   receives the vector its own dispatcher computed for its own text.
//!
//! The oracle is the batches each fake dispatcher received and the vector each
//! request was answered with. The window's queue is thread-local, so every
//! request runs on the test thread under one `block_on`.

use std::sync::{Arc, Mutex};

use brain_embed::{Dispatcher, EmbedError, VECTOR_DIM};
use brain_ops::embedding::embed_batched_reactor_safe;
use brain_ops::WriteEmbedHedge;
use futures_lite::future::{block_on, poll_once};
use tokio::sync::oneshot;

/// A dispatcher with one collector slot whose first pass waits until released.
/// Its vectors carry the text's serial and this endpoint's marker.
struct PausedDispatcher {
    marker: f32,
    batches: Mutex<Vec<Vec<String>>>,
    first_pass: Mutex<Option<oneshot::Receiver<()>>>,
}

impl PausedDispatcher {
    /// `paused` gates the first pass; an unpaused dispatcher answers at once.
    fn new(marker: f32, paused: bool) -> (Arc<Self>, Option<oneshot::Sender<()>>) {
        let (release, gate) = if paused {
            let (release, gate) = oneshot::channel();
            (Some(release), Some(gate))
        } else {
            (None, None)
        };
        (
            Arc::new(Self {
                marker,
                batches: Mutex::new(Vec::new()),
                first_pass: Mutex::new(gate),
            }),
            release,
        )
    }

    fn batches(&self) -> Vec<Vec<String>> {
        self.batches.lock().unwrap().clone()
    }

    fn vector(&self, text: &str) -> [f32; VECTOR_DIM] {
        let serial: f32 = text
            .rsplit(' ')
            .next()
            .and_then(|serial| serial.parse().ok())
            .expect("fixture texts end in a serial");
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = serial;
        vector[1] = self.marker;
        vector
    }
}

impl Dispatcher for PausedDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok(self.vector(text)) })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            self.batches
                .lock()
                .unwrap()
                .push(texts.iter().map(|text| (*text).to_owned()).collect());
            let gate = self.first_pass.lock().unwrap().take();
            if let Some(gate) = gate {
                gate.await
                    .map_err(|_| EmbedError::BatchFailed("first pass cancelled".into()))?;
            }
            Ok(texts.iter().map(|text| self.vector(text)).collect())
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn max_concurrent_passes(&self) -> usize {
        1
    }

    fn occupies_calling_thread(&self) -> bool {
        false
    }

    /// Both tenants' endpoints serve one model.
    fn fingerprint(&self) -> [u8; 16] {
        [0x42; 16]
    }
}

mod slot_isolation {
    use super::*;

    #[test]
    fn a_tenant_at_its_pass_bound_does_not_delay_another_tenants_write() {
        let (alpha, _) = PausedDispatcher::new(100.0, false);
        let (bravo, release_bravo) = PausedDispatcher::new(200.0, true);
        let release_bravo = release_bravo.unwrap();
        let alpha_embedder: Arc<dyn Dispatcher> = alpha.clone();
        let bravo_embedder: Arc<dyn Dispatcher> = bravo.clone();
        assert_eq!(alpha_embedder.fingerprint(), bravo_embedder.fingerprint());

        block_on(async {
            // B takes its only slot and parks inside its provider.
            let mut bravo_first = Box::pin(embed_batched_reactor_safe(
                &bravo_embedder,
                "bravo 11",
                WriteEmbedHedge::Off,
            ));
            assert!(poll_once(&mut bravo_first).await.is_none());
            // B's second request finds B at its bound and only queues.
            let mut bravo_second = Box::pin(embed_batched_reactor_safe(
                &bravo_embedder,
                "bravo 12",
                WriteEmbedHedge::Off,
            ));
            assert!(poll_once(&mut bravo_second).await.is_none());
            assert_eq!(bravo.batches(), vec![vec!["bravo 11".to_owned()]]);

            // A arrives while B is saturated: answered on its first poll.
            let mut alpha_only = Box::pin(embed_batched_reactor_safe(
                &alpha_embedder,
                "alpha 1",
                WriteEmbedHedge::Off,
            ));
            let vector = poll_once(&mut alpha_only)
                .await
                .expect("A's write is not held behind B's bound")
                .expect("A's write receives a vector");
            assert_eq!((vector[0], vector[1]), (1.0, 100.0));
            assert_eq!(
                alpha.batches(),
                vec![vec!["alpha 1".to_owned()]],
                "B's queued text never rides in A's batch"
            );
            assert!(poll_once(&mut bravo_second).await.is_none());

            // Releasing B answers its first request, and its next pass
            // collects the request it left queued.
            release_bravo.send(()).unwrap();
            let first = bravo_first.await.expect("B's first write is answered");
            let second = bravo_second.await.expect("B's queued write is answered");
            assert_eq!((first[0], first[1]), (11.0, 200.0));
            assert_eq!((second[0], second[1]), (12.0, 200.0));
        });

        assert_eq!(
            bravo.batches(),
            vec![vec!["bravo 11".to_owned()], vec!["bravo 12".to_owned()]],
            "A's text never rides in B's batch"
        );
        assert_eq!(alpha.batches().len(), 1);
    }

    #[test]
    fn several_writes_of_one_tenant_behind_a_paused_other_tenant_share_one_pass() {
        let (alpha, release_alpha) = PausedDispatcher::new(100.0, true);
        let release_alpha = release_alpha.unwrap();
        let (bravo, release_bravo) = PausedDispatcher::new(200.0, true);
        let release_bravo = release_bravo.unwrap();
        let alpha_embedder: Arc<dyn Dispatcher> = alpha.clone();
        let bravo_embedder: Arc<dyn Dispatcher> = bravo.clone();
        let later: Vec<(u64, String, String)> = (2..=4)
            .map(|serial| {
                (
                    serial,
                    format!("alpha {serial}"),
                    format!("bravo {}", serial + 10),
                )
            })
            .collect();

        block_on(async {
            let mut bravo_first = Box::pin(embed_batched_reactor_safe(
                &bravo_embedder,
                "bravo 11",
                WriteEmbedHedge::Off,
            ));
            assert!(poll_once(&mut bravo_first).await.is_none());
            let mut alpha_first = Box::pin(embed_batched_reactor_safe(
                &alpha_embedder,
                "alpha 1",
                WriteEmbedHedge::Off,
            ));
            assert!(poll_once(&mut alpha_first).await.is_none());
            // Both tenants hold their slot; later writes of each only queue,
            // interleaved by arrival.
            let mut queued = Vec::new();
            for (serial, alpha_text, bravo_text) in &later {
                let mut alpha_next = Box::pin(embed_batched_reactor_safe(
                    &alpha_embedder,
                    alpha_text,
                    WriteEmbedHedge::Off,
                ));
                assert!(poll_once(&mut alpha_next).await.is_none());
                let mut bravo_next = Box::pin(embed_batched_reactor_safe(
                    &bravo_embedder,
                    bravo_text,
                    WriteEmbedHedge::Off,
                ));
                assert!(poll_once(&mut bravo_next).await.is_none());
                queued.push((*serial, alpha_next, bravo_next));
            }

            release_alpha.send(()).unwrap();
            alpha_first.await.expect("A's first write is answered");
            for (serial, alpha_next, _) in &mut queued {
                let vector = alpha_next.await.expect("A's queued write is answered");
                assert_eq!((vector[0], vector[1]), (*serial as f32, 100.0));
            }
            release_bravo.send(()).unwrap();
            bravo_first.await.expect("B's first write is answered");
            for (serial, _, bravo_next) in &mut queued {
                let vector = bravo_next.await.expect("B's queued write is answered");
                assert_eq!((vector[0], vector[1]), ((*serial + 10) as f32, 200.0));
            }
        });

        let strings = |texts: &[&str]| texts.iter().map(|t| (*t).to_owned()).collect::<Vec<_>>();
        assert_eq!(
            alpha.batches(),
            vec![
                strings(&["alpha 1"]),
                strings(&["alpha 2", "alpha 3", "alpha 4"])
            ],
            "A's queued writes share its next pass and carry none of B's"
        );
        assert_eq!(
            bravo.batches(),
            vec![
                strings(&["bravo 11"]),
                strings(&["bravo 12", "bravo 13", "bravo 14"])
            ],
        );
    }
}
