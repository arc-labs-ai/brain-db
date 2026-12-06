//! Where a shard runs the classifier tier's forward pass.
//!
//! A shard's workers are `glommio::spawn_local` tasks on the same reactor
//! thread that serves every request routed to that shard. The GLiNER forward
//! pass behind the classifier tier is 3.82 s of uninterruptible CPU work per
//! micro-batch — 97% of one extraction cycle — with no await point inside it,
//! so a pass run on that thread holds every request on the shard for its full
//! length: against a 1.80 ms median, two writes in a ten-second window took
//! 3.93 s and 3.86 s, one per one-second tick. Budgeted calls pass the cycle
//! deadline and cancellation signal to the model.
//!
//! Glommio's blocking pool is where [`crate::statement_embed`] already sends
//! its embedder batch, for the same reason and with the same shape.
//!
//! ## Why the result returns over a channel
//!
//! The future `glommio::executor().spawn_blocking` hands back carries an `Rc`
//! into the reactor's blocking-thread queue, so it is not `Send`, while
//! `Extractor::run_batch` owes its caller a `Send` future. The handoff
//! therefore lives in its own local task and the `Send` future waits on a
//! one-slot channel for what that task produces.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use brain_extractors::classifier::model::{ClassifyBudget, ClassifyProgress};
use brain_extractors::classifier::offload::ClassifiedOutcomeFuture;

use brain_extractors::{ClassifiedBatchFuture, ClassifierModel, ClassifierOffload, ExtractorError};
use parking_lot::Mutex;
use tracing::Instrument;

type OffloadFuture<T> = Pin<Box<dyn Future<Output = Result<T, ExtractorError>> + Send + 'static>>;

/// Runs the classifier's batched forward pass on glommio's blocking pool,
/// leaving the shard's reactor free to answer requests while it runs.
///
/// Must be called from a task on a glommio executor — which is where the
/// extractor worker that drives the tier runs.
#[derive(Debug)]
pub struct GlommioClassifierOffload {
    admission: Mutex<Option<flume::Sender<()>>>,
    active: flume::Receiver<()>,
}

impl Default for GlommioClassifierOffload {
    fn default() -> Self {
        let (admission, active) = flume::bounded(0);
        Self {
            admission: Mutex::new(Some(admission)),
            active,
        }
    }
}

impl GlommioClassifierOffload {
    /// Close admission and wait for the reactor to collect every admitted result.
    ///
    /// Callers set the cancel flag for every admitted budget before draining.
    /// Budgeted calls stop at their next window boundary.
    pub async fn drain(&self) {
        drop(self.admission.lock().take());
        let _ = self.active.recv_async().await;
    }

    fn offload<T: Send + 'static>(
        &self,
        texts: Vec<String>,
        labels: Vec<String>,
        predict: impl FnOnce(&[(&str, &[&str])]) -> Result<T, ExtractorError> + Send + 'static,
    ) -> OffloadFuture<T> {
        let Some(lease) = self.admission.lock().as_ref().cloned() else {
            return Box::pin(std::future::ready(Err(ExtractorError::InferenceFailed {
                reason: "classifier offload is draining".into(),
            })));
        };
        let (tx, rx) = flume::bounded(1);
        let span = tracing::Span::current();
        let classify = async move {
            let classified = glommio::executor()
                .spawn_blocking(move || {
                    span.in_scope(|| {
                        let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
                        let inputs: Vec<(&str, &[&str])> = texts
                            .iter()
                            .map(|text| (text.as_str(), label_refs.as_slice()))
                            .collect();
                        predict(&inputs)
                    })
                })
                .await;
            let _ = tx.send_async(classified).await;
            drop(lease);
        };
        glommio::spawn_local(classify.in_current_span()).detach();

        Box::pin(async move {
            rx.recv_async().await.unwrap_or_else(|_| {
                Err(ExtractorError::InferenceFailed {
                    reason: "classifier offload task ended without returning a result".into(),
                })
            })
        })
    }
}

impl ClassifierOffload for GlommioClassifierOffload {
    fn predict_batch(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
    ) -> ClassifiedBatchFuture {
        self.offload(texts, labels, move |inputs| model.predict_batch(inputs))
    }

    fn predict_batch_within(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
        budget: ClassifyBudget,
    ) -> ClassifiedOutcomeFuture {
        self.offload(texts, labels, move |inputs| {
            model.predict_batch_within(inputs, &budget)
        })
    }

    fn predict_batch_resumable_within(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
        progress: Vec<Option<ClassifyProgress>>,
        budget: ClassifyBudget,
    ) -> ClassifiedOutcomeFuture {
        self.offload(texts, labels, move |inputs| {
            model.predict_batch_resumable_within(inputs, &progress, &budget)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use brain_extractors::ClassifiedSpan;
    use futures_lite::future::poll_once;

    use super::*;

    struct BlockedClassifier {
        entered: flume::Sender<()>,
        release: flume::Receiver<()>,
    }

    impl ClassifierModel for BlockedClassifier {
        fn predict(
            &self,
            _text: &str,
            _labels: &[&str],
        ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            let _ = self.entered.try_send(());
            let _ = self.release.recv();
            Ok(Vec::new())
        }

        fn version(&self) -> &str {
            "blocked-test-classifier"
        }
    }

    struct ProgressEchoClassifier;

    impl ClassifierModel for ProgressEchoClassifier {
        fn predict(
            &self,
            _text: &str,
            _labels: &[&str],
        ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            unreachable!("the resumable test calls the progress port")
        }

        fn predict_batch_resumable_within(
            &self,
            inputs: &[(&str, &[&str])],
            progress: &[Option<ClassifyProgress>],
            _budget: &ClassifyBudget,
        ) -> Result<brain_extractors::classifier::model::ClassifyOutcome, ExtractorError> {
            if inputs.len() != progress.len() {
                return Err(ExtractorError::InferenceFailed {
                    reason: "classifier progress row count does not match inputs".into(),
                });
            }
            Ok(
                brain_extractors::classifier::model::ClassifyOutcome::from_progress_rows(
                    inputs.iter().enumerate().map(|(index, _)| {
                        let state = progress[index].clone().expect("fixture progress row");
                        (state.spans().to_vec(), Some(state))
                    }),
                    0,
                ),
            )
        }

        fn version(&self) -> &str {
            "progress-echo"
        }
    }

    #[test]
    fn drain_waits_for_cancelled_prediction_and_refuses_new_work() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let offload = GlommioClassifierOffload::default();
                let (entered, running) = flume::bounded(1);
                let (release, blocked) = flume::bounded(0);
                let model: Arc<dyn ClassifierModel> = Arc::new(BlockedClassifier {
                    entered,
                    release: blocked,
                });
                let budget = Duration::from_secs(5);
                let predict = || {
                    offload.predict_batch(
                        model.clone(),
                        vec!["Alice".into()],
                        vec!["Person".into()],
                    )
                };

                let prediction = predict();
                glommio::timer::timeout(budget, async {
                    running.recv_async().await.unwrap();
                    Ok(())
                })
                .await
                .expect("the prediction must enter the blocking pool");
                drop(prediction);

                let mut drain = Box::pin(offload.drain());
                let drain_waited = poll_once(&mut drain).await.is_none();
                let rejected = poll_once(predict()).await;
                drop(release);
                if drain_waited {
                    glommio::timer::timeout(budget, async {
                        drain.await;
                        Ok(())
                    })
                    .await
                    .expect("drain must finish once the blocked prediction completes");
                }
                assert!(drain_waited, "drain returned with an active prediction");
                assert_eq!(
                    rejected,
                    Some(Err(ExtractorError::InferenceFailed {
                        reason: "classifier offload is draining".into(),
                    })),
                );
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn classifier_offload_progress_round_trips_through_blocking_pool() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let offload = GlommioClassifierOffload::default();
                let model: Arc<dyn ClassifierModel> = Arc::new(ProgressEchoClassifier);
                let labels = vec!["Person".to_owned()];
                let span = ClassifiedSpan {
                    label: "Person".into(),
                    text: "Alice".into(),
                    char_start: 0,
                    char_end: 5,
                    confidence: 0.9,
                };
                let progress = ClassifyProgress::new(
                    "Alice met Bob",
                    &["Person"],
                    "progress-echo",
                    1,
                    2,
                    vec![span.clone()],
                    false,
                );
                let budget = ClassifyBudget::new(
                    std::time::Instant::now() + Duration::from_secs(5),
                    Arc::new(std::sync::atomic::AtomicBool::new(false)),
                );
                let result = offload
                    .predict_batch_resumable_within(
                        model,
                        vec!["Alice met Bob".into()],
                        labels,
                        vec![Some(progress)],
                        budget,
                    )
                    .await
                    .expect("the offloaded result carries its input progress");
                let returned = result.progress(0).expect("partial row progress");
                assert_eq!(returned.next_label_group(), 1);
                assert_eq!(returned.next_window(), 2);
                assert_eq!(returned.spans(), &[span]);
                assert!(returned.matches("Alice met Bob", &["Person"], "progress-echo"));
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
