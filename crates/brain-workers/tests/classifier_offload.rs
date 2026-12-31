//! Grouped classifier dispatch, deadlines and cancellation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AssertionSchema, DetectionLabel, DetectionLabelGroup, DetectionLabelId, LabelGroupKind,
    SchemaGenerationId, SchemaViewLimits,
};
use brain_core::{EntityTypeId, MemoryId};
use brain_extractors::classifier::model::{
    ClassifyBudget, GroupedClassifyOutcome, GroupedClassifyRequest,
};
use brain_extractors::classifier::ClassifierDetectionConfig;
use brain_extractors::framework::assertion_stages::{DetectInput, DetectLimits, DetectPort};
use brain_extractors::{
    materialize_classifier_extractor, ClassifiedSpan, ClassifierModel, ClassifierOffload,
    ExtractorError, MaterializeDeps,
};
use brain_workers::GlommioClassifierOffload;

#[derive(Default)]
struct ThreadRecordingModel {
    ran_on: Mutex<Option<ThreadId>>,
}

impl ThreadRecordingModel {
    fn ran_on(&self) -> Option<ThreadId> {
        *self.ran_on.lock().expect("thread record")
    }
}

impl ClassifierModel for ThreadRecordingModel {
    fn predict(
        &self,
        _text: &str,
        _labels: &[&str],
    ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        *self.ran_on.lock().expect("thread record") = Some(std::thread::current().id());
        Ok(Vec::new())
    }

    fn version(&self) -> &str {
        "thread-recording"
    }
}

fn active_schema() -> AssertionSchema {
    AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([DetectionLabelGroup {
            key: "test:referents".into(),
            kind: LabelGroupKind::Entity,
            labels: Box::new([DetectionLabel {
                id: DetectionLabelId(0),
                key: "person".into(),
                prompt: "identifiable person".into(),
                entity_type: Some(EntityTypeId::from(1)),
            }]),
        }]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 256,
        },
    )
    .unwrap()
}

fn detect_input<'a>(
    schema: &'a AssertionSchema,
    text: &'a str,
    deadline: Instant,
) -> DetectInput<'a> {
    DetectInput {
        memory_id: MemoryId::pack(0, 1, 0),
        text,
        schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 1,
        },
    }
}

fn drive_one_batch(model: Arc<ThreadRecordingModel>, offload_wired: bool) -> (ThreadId, ThreadId) {
    let deps = MaterializeDeps {
        classifier_model: Some(model.clone()),
        classifier_offload: offload_wired
            .then(|| Arc::new(GlommioClassifierOffload::default()) as Arc<dyn ClassifierOffload>),
        ..MaterializeDeps::default()
    };
    let detector = materialize_classifier_extractor(&deps, ClassifierDetectionConfig::default());
    assert_eq!(detector.is_some(), offload_wired);
    let schema = active_schema();
    let reactor_thread = glommio::LocalExecutor::default().run(async {
        let deadline = Instant::now() + Duration::from_secs(5);
        let input = detect_input(&schema, "Priya Sharma joined the platform team", deadline);
        match detector {
            Some(detector) => {
                let result = detector.detect(input).await.unwrap();
                assert_eq!(result.schema_generation_id(), schema.schema_generation_id());
                assert!(result.value().as_slice().is_empty());
            }
            None => {
                let mut request = GroupedClassifyRequest::new(&input, None).unwrap();
                let budget = ClassifyBudget::new(deadline, Arc::default());
                let outcome = model.predict_grouped(&mut request, &budget).unwrap();
                let GroupedClassifyOutcome::Complete(groups) = outcome else {
                    panic!("expected a complete inline batch");
                };
                assert_eq!(groups.len(), 1, "one result for the declared group");
            }
        }
        std::thread::current().id()
    });

    let ran_on = model.ran_on().expect("the forward pass must have run");
    (reactor_thread, ran_on)
}

#[test]
fn an_offloaded_forward_pass_leaves_the_reactor_thread() {
    let model = Arc::new(ThreadRecordingModel::default());
    let (reactor_thread, ran_on) = drive_one_batch(model, true);
    assert_ne!(
        ran_on, reactor_thread,
        "the forward pass ran on the reactor thread, so every request on this \
         shard waits out its 3.8 s",
    );
}

#[test]
fn without_an_offloader_the_forward_pass_holds_the_reactor_thread() {
    let model = Arc::new(ThreadRecordingModel::default());
    let (reactor_thread, ran_on) = drive_one_batch(model, false);
    assert_eq!(
        ran_on, reactor_thread,
        "with no offloader the pass runs inline; if it does not, the sibling \
         test proves nothing",
    );
}

struct WindowedModel {
    entered: flume::Sender<()>,
}

impl ClassifierModel for WindowedModel {
    fn predict(
        &self,
        _text: &str,
        _labels: &[&str],
    ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        panic!("budgeted offload must use predict_grouped");
    }

    fn predict_grouped(
        &self,
        request: &mut GroupedClassifyRequest,
        budget: &ClassifyBudget,
    ) -> Result<GroupedClassifyOutcome, ExtractorError> {
        self.entered.try_send(()).unwrap();
        while !budget.is_spent() {
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(request.defer())
    }

    fn version(&self) -> &str {
        "windowed-test"
    }
}

#[test]
fn budget_deadline_returns_partial_within_margin() {
    glommio::LocalExecutor::default().run(async {
        let offload = GlommioClassifierOffload::default();
        let (entered, running) = flume::bounded(1);
        let started = Instant::now();
        let schema = active_schema();
        let input = detect_input(&schema, "Alice", started + Duration::from_millis(200));
        let request = GroupedClassifyRequest::new(&input, None).unwrap();
        let outcome = offload
            .predict_grouped(Arc::new(WindowedModel { entered }), request, Arc::default())
            .await
            .unwrap();

        assert!(started.elapsed() <= Duration::from_millis(250));
        assert!(running.try_recv().is_ok());
        assert!(matches!(outcome, GroupedClassifyOutcome::Deferred(_)));
    });
}

#[test]
fn cancel_flag_stops_call_and_drain_returns() {
    glommio::LocalExecutor::default().run(async {
        let offload = GlommioClassifierOffload::default();
        let (entered, running) = flume::bounded(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let schema = active_schema();
        let input = detect_input(&schema, "Alice", Instant::now() + Duration::from_secs(5));
        let request = GroupedClassifyRequest::new(&input, None).unwrap();
        // The prediction runs as its caller's task does: polled from the
        // start, so it is admitted and enters the classifier.
        let prediction = glommio::spawn_local(offload.predict_grouped(
            Arc::new(WindowedModel { entered }),
            request,
            cancel.clone(),
        ))
        .detach();
        glommio::timer::timeout(Duration::from_secs(1), async {
            running.recv_async().await.unwrap();
            Ok(())
        })
        .await
        .expect("the classifier must start before cancellation");

        cancel.store(true, Ordering::Relaxed);
        glommio::timer::timeout(Duration::from_millis(250), async {
            offload.drain().await;
            Ok(())
        })
        .await
        .expect("the admitted classifier call must stop when cancelled");
        let outcome = prediction
            .await
            .expect("the prediction task completes")
            .unwrap();
        assert!(matches!(outcome, GroupedClassifyOutcome::Deferred(_)));
    });
}
