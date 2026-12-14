//! Bounded blocking-pool dispatch for the shard's classifier jobs.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use brain_extractors::classifier::model::{
    ClassifyBudget, ClassifyProgress, GroupedClassifyOutcome, GroupedClassifyRequest,
    CLASSIFIER_FRAME_BYTES,
};
use brain_extractors::classifier::offload::{ClassifiedOutcomeFuture, GroupedClassifiedFuture};
use brain_extractors::{ClassifiedBatchFuture, ClassifierModel, ClassifierOffload, ExtractorError};
use parking_lot::Mutex;
use tracing::Instrument;

type OffloadFuture<T> = Pin<Box<dyn Future<Output = Result<T, ExtractorError>> + Send + 'static>>;

/// Runs admitted classifier work on the shard's blocking pool.
#[derive(Debug)]
pub struct GlommioClassifierOffload {
    admission: Arc<Mutex<Admission>>,
    active: flume::Receiver<()>,
}

#[derive(Debug)]
struct Admission {
    open: Option<flume::Sender<()>>,
    max_jobs: usize,
    max_bytes: usize,
    jobs: usize,
    bytes: usize,
}

struct Reservation {
    admission: Arc<Mutex<Admission>>,
    bytes: usize,
}

struct Admitted {
    active: flume::Sender<()>,
    reservation: Reservation,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut admission = self.admission.lock();
        admission.jobs -= 1;
        admission.bytes -= self.bytes;
    }
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Default for GlommioClassifierOffload {
    fn default() -> Self {
        let bounds = brain_core::bounds::active();
        let (admission, active) = flume::bounded(0);
        Self {
            admission: Arc::new(Mutex::new(Admission {
                open: Some(admission),
                max_jobs: bounds.blocking_pool_width.min(bounds.inflight_memories),
                max_bytes: usize::try_from(bounds.derivation_budget_bytes / bounds.shards as u64)
                    .unwrap_or(usize::MAX),
                jobs: 0,
                bytes: 0,
            })),
            active,
        }
    }
}

impl GlommioClassifierOffload {
    /// Close admission and wait for all admitted blocking work to finish.
    pub async fn drain(&self) {
        drop(self.admission.lock().open.take());
        let _ = self.active.recv_async().await;
    }

    fn reserve(&self, bytes: usize) -> Result<Admitted, ExtractorError> {
        let mut admission = self.admission.lock();
        let active = admission
            .open
            .as_ref()
            .ok_or_else(|| unavailable("offload_draining", "classifier offload is draining"))?;
        if bytes > admission.max_bytes {
            return Err(ExtractorError::ResourceLimit {
                index: 0,
                limit: "classifier offload bytes",
            });
        }
        if admission.jobs >= admission.max_jobs || bytes > admission.max_bytes - admission.bytes {
            return Err(unavailable(
                "overloaded",
                "classifier offload capacity is occupied",
            ));
        }
        let active = active.clone();
        admission.jobs += 1;
        admission.bytes += bytes;
        Ok(Admitted {
            active,
            reservation: Reservation {
                admission: Arc::clone(&self.admission),
                bytes,
            },
        })
    }

    fn offload<T: Send + 'static>(
        Admitted {
            active,
            reservation,
        }: Admitted,
        predict: impl FnOnce() -> Result<T, ExtractorError> + Send + 'static,
    ) -> OffloadFuture<T> {
        let (tx, rx) = flume::bounded(1);
        let span = tracing::Span::current();
        let classify = async move {
            let classified = glommio::executor()
                .spawn_blocking(move || span.in_scope(predict))
                .await;
            let _ = tx.try_send((classified, reservation));
            drop(active);
        };
        glommio::spawn_local(classify.in_current_span()).detach();

        Box::pin(async move {
            let (classified, _reservation) = rx.recv_async().await.map_err(|_| {
                unavailable(
                    "offload_ended",
                    "classifier offload ended before returning a result",
                )
            })?;
            classified
        })
    }

    fn offload_batch<T: Send + 'static>(
        &self,
        texts: Vec<String>,
        labels: Vec<String>,
        predict: impl FnOnce(&[(&str, &[&str])]) -> Result<T, ExtractorError> + Send + 'static,
    ) -> OffloadFuture<T> {
        let bytes = texts
            .iter()
            .chain(&labels)
            .fold(CLASSIFIER_FRAME_BYTES, |bytes, text| {
                bytes
                    .saturating_add(size_of::<String>())
                    .saturating_add(text.capacity())
            });
        let admitted = match self.reserve(bytes) {
            Ok(admitted) => admitted,
            Err(error) => return Box::pin(std::future::ready(Err(error))),
        };
        Self::offload(admitted, move || {
            let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
            let inputs: Vec<(&str, &[&str])> = texts
                .iter()
                .map(|text| (text.as_str(), label_refs.as_slice()))
                .collect();
            predict(&inputs)
        })
    }
}

fn unavailable(code: &'static str, reason: &str) -> ExtractorError {
    ExtractorError::ClassifierUnavailable {
        code,
        reason: reason.into(),
    }
}

impl ClassifierOffload for GlommioClassifierOffload {
    fn predict_grouped(
        &self,
        model: Arc<dyn ClassifierModel>,
        mut request: GroupedClassifyRequest,
        cancel: Arc<AtomicBool>,
    ) -> GroupedClassifiedFuture {
        let abandonment = CancelOnDrop(Arc::new(AtomicBool::new(false)));
        let budget = ClassifyBudget::new(request.deadline(), cancel)
            .with_abandonment(Arc::clone(&abandonment.0));
        if budget.is_spent() {
            return Box::pin(std::future::ready(Ok(request.defer())));
        }
        let admitted = match self.reserve(request.reservation_bytes()) {
            Ok(admitted) => admitted,
            Err(ExtractorError::ClassifierUnavailable { .. }) => {
                return Box::pin(std::future::ready(Ok(request.defer())));
            }
            Err(error) => return Box::pin(std::future::ready(Err(error))),
        };
        let result = Self::offload(admitted, move || {
            if budget.is_spent() {
                return Ok(request.defer());
            }
            let outcome = model.predict_grouped(&mut request, &budget)?;
            if matches!(outcome, GroupedClassifyOutcome::Complete(_)) && budget.is_spent() {
                return Ok(request.defer());
            }
            request.validate_outcome(&outcome)?;
            Ok(outcome)
        });
        Box::pin(async move {
            let _abandonment = abandonment;
            result.await
        })
    }

    fn predict_batch(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
    ) -> ClassifiedBatchFuture {
        self.offload_batch(texts, labels, move |inputs| model.predict_batch(inputs))
    }

    fn predict_batch_within(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
        budget: ClassifyBudget,
    ) -> ClassifiedOutcomeFuture {
        self.offload_batch(texts, labels, move |inputs| {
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
        self.offload_batch(texts, labels, move |inputs| {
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
                    Some(Err(unavailable(
                        "offload_draining",
                        "classifier offload is draining"
                    ))),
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
