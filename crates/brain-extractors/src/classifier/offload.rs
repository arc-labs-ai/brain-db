//! Classifier dispatch outside the caller's executor thread.

use std::future::Future;
use std::pin::Pin;
use std::sync::{atomic::AtomicBool, Arc};

use super::model::{
    ClassifiedSpan, ClassifierModel, ClassifyBudget, ClassifyOutcome, ClassifyProgress,
    GroupedClassifyOutcome, GroupedClassifyRequest,
};
use crate::framework::extractor::ExtractorError;

/// One batched classification: one span vector per input text, in input
/// order.
pub type ClassifiedBatch = Result<Vec<Vec<ClassifiedSpan>>, ExtractorError>;

/// Boxed future carrying a batched classification.
///
/// `Send`, because [`crate::framework::extractor::Extractor::run_batch`]
/// returns a `Send` future and the classifier tier is driven through it.
pub type ClassifiedBatchFuture = Pin<Box<dyn Future<Output = ClassifiedBatch> + Send + 'static>>;

/// Classification spans and per-input completion.
pub type ClassifiedOutcome = Result<ClassifyOutcome, ExtractorError>;

/// Owned future carrying a budgeted classification.
pub type ClassifiedOutcomeFuture =
    Pin<Box<dyn Future<Output = ClassifiedOutcome> + Send + 'static>>;

pub type GroupedClassifiedFuture =
    Pin<Box<dyn Future<Output = Result<GroupedClassifyOutcome, ExtractorError>> + Send + 'static>>;

/// A dispatch either runs off the calling executor or refuses admission.
pub trait ClassifierOffload: Send + Sync {
    fn predict_grouped(
        &self,
        _model: Arc<dyn ClassifierModel>,
        _request: GroupedClassifyRequest,
        _cancel: Arc<AtomicBool>,
    ) -> GroupedClassifiedFuture {
        Box::pin(std::future::ready(Err(
            ExtractorError::ClassifierUnavailable {
                code: "group_dispatch_unavailable",
                reason: "classifier offload does not provide grouped dispatch".into(),
            },
        )))
    }

    /// Classify each of `texts` against the shared `labels`, off the calling
    /// thread.
    ///
    /// The offload owns the inputs until dispatch completes.
    fn predict_batch(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
    ) -> ClassifiedBatchFuture;

    /// Implementors that can observe the budget override this method.
    /// The default reports every input finished.
    fn predict_batch_within(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
        _budget: ClassifyBudget,
    ) -> ClassifiedOutcomeFuture {
        let batch = self.predict_batch(model, texts, labels);
        Box::pin(async move {
            batch
                .await
                .map(|spans| ClassifyOutcome::from_rows(spans.into_iter().map(|s| (s, true)), 0))
        })
    }

    /// Run resumable row work off the caller. Progress remains paired with its
    /// input row through the owned blocking task.
    fn predict_batch_resumable_within(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
        progress: Vec<Option<ClassifyProgress>>,
        budget: ClassifyBudget,
    ) -> ClassifiedOutcomeFuture;
}
