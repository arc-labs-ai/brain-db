//! Tests covering the full classifier surface: config, model, extractor,
//! and statement-kind pattern matcher.

#![cfg(test)]

use std::path::{Path, PathBuf};
use std::sync::{atomic::AtomicBool, Arc};
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AssertionSchema, DetectFailure, DetectedSpans, DetectionLabel, DetectionLabelGroup,
    DetectionLabelId, LabelGroupKind, SchemaGenerationId, SchemaViewLimits, SpanId,
};
use brain_core::{EntityTypeId, MemoryId};
use candle_core::Device;
use futures_lite::future::block_on;

use super::config::{default_xdg_model_dir_with, ClassifierConfig, ClassifierDetectionConfig};
use super::extractor::ClassifierExtractor;
use super::model::{
    ClassifiedSpan, ClassifierModel, ClassifyBudget, ClassifyProgress, GroupedClassifyRequest,
    LocalClassifier, CLASSIFIER_MAX_INPUT_BYTES,
};
use super::offload::{
    ClassifiedBatchFuture, ClassifiedOutcomeFuture, ClassifierOffload, GroupedClassifiedFuture,
};
use super::{
    DEFAULT_CLASSIFIER_THRESHOLD, DEFAULT_MAX_SEQ_LEN, NER_MODEL_DIR_NAME, NER_MODEL_REQUIRED_FILES,
};
use crate::framework::assertion_stages::{DetectInput, DetectLimits, DetectPort, StageOutput};
use crate::framework::extractor::ExtractorError;

// ----- ClassifierConfig defaults ----------------------------------------

#[test]
fn config_default_disables_classifier() {
    let c = ClassifierConfig::default();
    assert!(!c.has_path());
    assert!(matches!(c.device, Device::Cpu));
    assert_eq!(c.max_seq_len, DEFAULT_MAX_SEQ_LEN);
    assert!((c.threshold - DEFAULT_CLASSIFIER_THRESHOLD).abs() < 1e-6);
}

#[test]
fn config_with_model_path_keeps_defaults() {
    let c = ClassifierConfig::with_model_path("/tmp/ner".into());
    assert_eq!(c.model_path(), Path::new("/tmp/ner"));
    assert_eq!(c.max_seq_len, DEFAULT_MAX_SEQ_LEN);
}

// ----- LocalClassifier::load error paths -------------------------------

#[test]
fn load_returns_error_when_path_is_none() {
    let cfg = ClassifierConfig::unloaded();
    let err = LocalClassifier::load(&cfg).unwrap_err();
    assert!(
        matches!(err, ExtractorError::ModelNotFound { ref id }
            if id.contains("model_path unset")),
        "got {err:?}"
    );
}

#[test]
fn load_returns_error_when_explicit_path_is_empty() {
    let cfg = ClassifierConfig::with_model_path(Path::new("").to_path_buf());
    let err = LocalClassifier::load(&cfg).unwrap_err();
    assert!(matches!(err, ExtractorError::ModelNotFound { id } if id == "not a directory: "));
}

#[test]
fn load_returns_error_when_directory_missing() {
    let cfg = ClassifierConfig::with_model_path("/this/does/not/exist/420".into());
    let err = LocalClassifier::load(&cfg).unwrap_err();
    assert!(matches!(err, ExtractorError::ModelNotFound { .. }));
}

#[test]
fn load_returns_error_when_required_files_missing() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = ClassifierConfig::with_model_path(dir.path().to_path_buf());
    let err = LocalClassifier::load(&cfg).unwrap_err();
    assert!(matches!(err, ExtractorError::ModelNotFound { .. }));
}

// ----- Grouped detection ------------------------------------------------

type DetectionResult = Result<StageOutput<DetectedSpans>, DetectFailure>;

type GroupFixture<'a> = (&'a str, LabelGroupKind, &'a [(&'a str, &'a str)]);

fn schema(generation: u8, groups: &[GroupFixture<'_>]) -> AssertionSchema {
    let mut ordinals = 0u16..;
    let groups = groups
        .iter()
        .map(|&(key, kind, prompts)| DetectionLabelGroup {
            key: key.into(),
            kind,
            labels: prompts
                .iter()
                .map(|&(key, prompt)| {
                    let ordinal = ordinals.next().unwrap();
                    DetectionLabel {
                        id: DetectionLabelId(ordinal),
                        key: key.into(),
                        prompt: prompt.into(),
                        entity_type: (kind == LabelGroupKind::Entity)
                            .then(|| EntityTypeId::from(u32::from(ordinal) + 1)),
                    }
                })
                .collect(),
        })
        .collect();
    AssertionSchema::new(
        SchemaGenerationId::from_bytes([generation; 32]),
        groups,
        Box::new([]),
        SchemaViewLimits {
            max_entries: 128,
            max_text_bytes: 8192,
        },
    )
    .unwrap()
}

fn entity_schema(prompts: &[(&str, &str)]) -> AssertionSchema {
    schema(1, &[("referents", LabelGroupKind::Entity, prompts)])
}

struct InlineOffload;

impl ClassifierOffload for InlineOffload {
    fn predict_grouped(
        &self,
        model: Arc<dyn ClassifierModel>,
        mut request: GroupedClassifyRequest,
        cancel: Arc<AtomicBool>,
    ) -> GroupedClassifiedFuture {
        let budget = ClassifyBudget::new(request.deadline(), cancel);
        Box::pin(async move { model.predict_grouped(&mut request, &budget) })
    }

    fn predict_batch(
        &self,
        _: Arc<dyn ClassifierModel>,
        _: Vec<String>,
        _: Vec<String>,
    ) -> ClassifiedBatchFuture {
        panic!("expected grouped detection");
    }

    fn predict_batch_resumable_within(
        &self,
        _: Arc<dyn ClassifierModel>,
        _: Vec<String>,
        _: Vec<String>,
        _: Vec<Option<ClassifyProgress>>,
        _: ClassifyBudget,
    ) -> ClassifiedOutcomeFuture {
        panic!("expected grouped detection");
    }
}

fn detector(model: Arc<dyn ClassifierModel>, threshold: f32) -> ClassifierExtractor {
    ClassifierExtractor::new(
        model,
        Arc::new(InlineOffload),
        ClassifierDetectionConfig::new(threshold).unwrap(),
    )
}

fn detect(ext: &ClassifierExtractor, schema: &AssertionSchema, text: &str) -> DetectionResult {
    detect_with_budget(ext, schema, text, 8)
}

fn detect_with_budget(
    ext: &ClassifierExtractor,
    schema: &AssertionSchema,
    text: &str,
    max_group_windows: usize,
) -> DetectionResult {
    block_on(ext.detect(DetectInput {
        memory_id: MemoryId::pack(0, 1, 0),
        text,
        schema,
        deadline: Instant::now() + Duration::from_secs(60),
        limits: DetectLimits {
            max_group_windows,
            max_findings: 128,
        },
    }))
}

struct LabelCaptureModel {
    seen: parking_lot::Mutex<Vec<Vec<String>>>,
    spans: Vec<ClassifiedSpan>,
    unavailable: bool,
}

impl LabelCaptureModel {
    fn new(spans: Vec<ClassifiedSpan>) -> Self {
        Self {
            seen: parking_lot::Mutex::new(Vec::new()),
            spans,
            unavailable: false,
        }
    }
}

impl ClassifierModel for LabelCaptureModel {
    fn predict(&self, _text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        self.seen
            .lock()
            .push(labels.iter().map(|label| (*label).into()).collect());
        if self.unavailable {
            return Err(ExtractorError::ModelNotFound {
                id: "classifier model unavailable".into(),
            });
        }
        Ok(self.spans.clone())
    }

    fn version(&self) -> &str {
        "label-capture"
    }
}

fn span(label: &str, text: &str, start: usize, score: f32) -> ClassifiedSpan {
    ClassifiedSpan {
        label: label.into(),
        text: text.into(),
        char_start: start,
        char_end: start + text.len(),
        confidence: score,
    }
}

#[test]
fn classifier_preserves_citations_across_bounded_utf8_requests() {
    struct NamedUnits;

    impl ClassifierModel for NamedUnits {
        fn predict(
            &self,
            text: &str,
            labels: &[&str],
        ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            assert!(text.len() <= CLASSIFIER_MAX_INPUT_BYTES);
            let hits = ["Unitα", "Unitβ"]
                .into_iter()
                .filter_map(|name| {
                    text.find(name)
                        .map(|start| span(labels[0], name, start, 0.9))
                })
                .collect();
            Ok(hits)
        }

        fn version(&self) -> &str {
            "named-units"
        }
    }

    let text = format!(
        "Unitα {} Unitβ",
        "界".repeat(CLASSIFIER_MAX_INPUT_BYTES.div_ceil(3))
    );
    let detector = detector(Arc::new(NamedUnits), 0.5);
    let schema = entity_schema(&[("fixture:unit", "named unit")]);
    let output = detect(&detector, &schema, &text).unwrap();
    let citations: Vec<_> = output
        .value()
        .as_slice()
        .iter()
        .map(|finding| finding.span.slice(&text).unwrap())
        .collect();
    assert_eq!(citations, ["Unitα", "Unitβ"]);
}

#[test]
fn unavailable_classifier_returns_typed_failure() {
    let model = Arc::new(LabelCaptureModel {
        unavailable: true,
        ..LabelCaptureModel::new(Vec::new())
    });
    let ext = detector(model, 0.5);
    let schema = entity_schema(&[("fixture:Person", "person name")]);
    assert_eq!(
        detect(&ext, &schema, "Alice"),
        Err(DetectFailure::Unavailable)
    );
}

#[test]
fn detect_passes_declared_prompts_in_group_order() {
    let model = Arc::new(LabelCaptureModel::new(Vec::new()));
    let ext = detector(model.clone(), 0.5);
    let schema = schema(
        1,
        &[
            (
                "referents",
                LabelGroupKind::Entity,
                &[("fixture:Person", "person name")],
            ),
            (
                "times",
                LabelGroupKind::TimeExpression,
                &[("when", "time expression")],
            ),
        ],
    );
    let result = detect(&ext, &schema, "Alice arrived.").unwrap();
    assert!(result.value().as_slice().is_empty());
    assert_eq!(*model.seen.lock(), [["person name"], ["time expression"]]);
}

#[test]
fn detect_retains_temporal_finding_with_active_label_and_threshold() {
    const PROMPT: &str = "date, time, duration or temporal reference";
    let text = "Élan moved yesterday.";
    let start = text.find("yesterday").unwrap();
    let model = Arc::new(LabelCaptureModel::new(vec![span(
        PROMPT,
        "yesterday",
        start,
        0.925,
    )]));
    let schema = schema(
        1,
        &[(
            "temporal",
            LabelGroupKind::TimeExpression,
            &[("when", PROMPT)],
        )],
    );
    let accepted = detect(
        &detector(model.clone(), DEFAULT_CLASSIFIER_THRESHOLD),
        &schema,
        text,
    )
    .unwrap();
    let [finding] = accepted.value().as_slice() else {
        panic!("expected the time expression");
    };
    assert_eq!(finding.span.slice(text).unwrap(), "yesterday");
    assert_eq!(finding.label, DetectionLabelId(0));
    let filtered = detect(&detector(model.clone(), 0.95), &schema, text).unwrap();
    assert!(filtered.value().as_slice().is_empty());
    assert_eq!(*model.seen.lock(), [[PROMPT], [PROMPT]]);
}

#[test]
fn each_attempt_uses_its_current_schema_label_snapshot() {
    let model = Arc::new(LabelCaptureModel::new(Vec::new()));
    let ext = detector(model.clone(), 0.5);
    let first = entity_schema(&[("fixture:Person", "person name")]);
    let second = schema(
        2,
        &[(
            "referents",
            LabelGroupKind::Entity,
            &[
                ("fixture:Person", "person name"),
                ("fixture:Drug", "drug name"),
            ],
        )],
    );
    for active in [&first, &second] {
        let result = detect(&ext, active, "text").unwrap();
        assert_eq!(result.schema_generation_id(), active.schema_generation_id());
    }
    assert_eq!(
        *model.seen.lock(),
        [vec!["person name"], vec!["person name", "drug name"]]
    );
}

#[test]
fn every_schema_label_is_forwarded_and_later_findings_keep_their_label() {
    let prompts: Vec<_> = (0..70).map(|i| format!("fixture:T{i:02}")).collect();
    let names: Vec<_> = (0..70).map(|i| format!("type {i:02}")).collect();
    let labels: Vec<_> = prompts
        .iter()
        .zip(&names)
        .map(|(key, prompt)| (key.as_str(), prompt.as_str()))
        .collect();
    let schema = entity_schema(&labels);
    let model = Arc::new(LabelCaptureModel::new(vec![span(
        &names[69], "Alice", 0, 0.97,
    )]));
    let ext = detector(model.clone(), 0.5);

    for text in ["Alice", "Alice again", "Alice here"] {
        let result = detect(&ext, &schema, text).unwrap();
        let [finding] = result.value().as_slice() else {
            panic!("expected one finding");
        };
        let label = schema.detection_labels().get(finding.label).unwrap();
        assert_eq!(finding.label, DetectionLabelId(69));
        assert_eq!(label.key.as_ref(), prompts[69]);
        assert_eq!(finding.span.slice(text).unwrap(), "Alice");
    }
    assert_eq!(*model.seen.lock(), [names.clone(), names.clone(), names]);
}

#[test]
fn model_prompt_maps_to_declared_label_and_cited_bytes() {
    let model = Arc::new(LabelCaptureModel::new(vec![span(
        "person name",
        "Alice",
        0,
        0.97,
    )]));
    let ext = detector(model, 0.5);
    let schema = entity_schema(&[("fixture:Person", "person name")]);
    let text = "Alice ...";
    let result = detect(&ext, &schema, text).unwrap();
    let [finding] = result.value().as_slice() else {
        panic!("expected one finding");
    };
    assert_eq!(finding.label, DetectionLabelId(0));
    assert_eq!(finding.id, SpanId(0));
    assert_eq!(finding.span.slice(text).unwrap(), "Alice");
    assert_eq!(finding.score, 0.97);
}

#[test]
fn unknown_model_prompt_refuses_the_grouped_result() {
    let model = Arc::new(LabelCaptureModel::new(vec![
        span("animal name", "Hedwig", 0, 0.95),
        span("person name", "Harry", 10, 0.95),
    ]));
    let ext = detector(model, 0.5);
    let schema = entity_schema(&[("fixture:Person", "person name")]);
    assert_eq!(
        detect(&ext, &schema, "Hedwig by Harry"),
        Err(DetectFailure::InvalidOutput)
    );
}

#[test]
fn empty_schema_completes_without_running_the_model() {
    let model = Arc::new(LabelCaptureModel::new(Vec::new()));
    let ext = detector(model.clone(), 0.5);
    let result = detect(&ext, &schema(1, &[]), "hi").unwrap();
    assert!(result.value().as_slice().is_empty());
    assert!(model.seen.lock().is_empty());
}

#[test]
fn detect_filters_below_confidence_threshold() {
    let model = Arc::new(LabelCaptureModel::new(vec![
        span("person name", "Alice", 0, 0.95),
        span("person name", "Bob", 10, 0.4),
    ]));
    let ext = detector(model, 0.6);
    let schema = entity_schema(&[("fixture:Person", "person name")]);
    let text = "Alice met Bob";
    let result = detect(&ext, &schema, text).unwrap();
    let [finding] = result.value().as_slice() else {
        panic!("expected one finding");
    };
    assert_eq!(finding.span.slice(text).unwrap(), "Alice");
}

// ----- ClassifierConfig accessors --------------------------------------

#[test]
fn config_has_path_and_model_path_accessors() {
    let unloaded = ClassifierConfig::unloaded();
    assert!(!unloaded.has_path());
    assert_eq!(unloaded.model_path(), std::path::Path::new(""));

    let loaded = ClassifierConfig::with_model_path("/srv/ner".into());
    assert!(loaded.has_path());
    assert_eq!(loaded.model_path(), std::path::Path::new("/srv/ner"));
}

// ----- Auto-discovery cascade ------------------------------------------

/// Builds a deterministic env reader from a vector of owned
/// `(key, value)` pairs so each test can describe exactly the env
/// it cares about without touching the global process env. Owning
/// the strings sidesteps lifetime fights with `tempfile::TempDir`
/// paths that don't outlive the test scope.
fn env_fn(pairs: Vec<(String, String)>) -> impl Fn(&str) -> Option<String> {
    move |k| {
        pairs
            .iter()
            .find_map(|(name, value)| (name == k).then(|| value.clone()))
    }
}

fn env_pair(k: &str, v: &str) -> (String, String) {
    (k.to_string(), v.to_string())
}

/// Materialise a directory containing every required model file as
/// a one-byte stub so `Path::is_file` succeeds on each entry.
fn write_fake_model_dir(dir: &std::path::Path) {
    std::fs::create_dir_all(dir).expect("mkdir model dir");
    for f in NER_MODEL_REQUIRED_FILES {
        let path = dir.join(f);
        std::fs::create_dir_all(path.parent().expect("model file parent"))
            .expect("mkdir model file parent");
        std::fs::write(path, b"x").expect("write stub file");
    }
}

#[test]
fn auto_discover_returns_unloaded_when_env_unset_and_default_path_missing() {
    let tmp = tempfile::tempdir().unwrap();
    let env = env_fn(vec![env_pair(
        "XDG_DATA_HOME",
        tmp.path().to_str().unwrap(),
    )]);
    let is_file = |p: &Path| p.is_file();
    let cfg = ClassifierConfig::auto_discover_with(&env, &is_file);
    assert!(
        !cfg.has_path(),
        "expected unloaded; got {:?}",
        cfg.model_path()
    );
}

#[test]
fn auto_discover_returns_with_path_when_env_unset_and_default_path_valid() {
    let tmp = tempfile::tempdir().unwrap();
    let model_dir = tmp
        .path()
        .join("brain")
        .join("models")
        .join(NER_MODEL_DIR_NAME);
    write_fake_model_dir(&model_dir);

    let env = env_fn(vec![env_pair(
        "XDG_DATA_HOME",
        tmp.path().to_str().unwrap(),
    )]);
    let is_file = |p: &Path| p.is_file();
    let cfg = ClassifierConfig::auto_discover_with(&env, &is_file);
    assert_eq!(cfg.model_path(), model_dir.as_path());
}

#[test]
fn auto_discover_skips_default_when_one_required_file_missing() {
    let tmp = tempfile::tempdir().unwrap();
    let model_dir = tmp
        .path()
        .join("brain")
        .join("models")
        .join(NER_MODEL_DIR_NAME);
    write_fake_model_dir(&model_dir);
    // Remove one of the required files to simulate a broken install.
    std::fs::remove_file(model_dir.join("tokenizer.json")).unwrap();

    let env = env_fn(vec![env_pair(
        "XDG_DATA_HOME",
        tmp.path().to_str().unwrap(),
    )]);
    let is_file = |p: &Path| p.is_file();
    let cfg = ClassifierConfig::auto_discover_with(&env, &is_file);
    assert!(
        !cfg.has_path(),
        "missing tokenizer.json should drop the config back to unloaded"
    );
}

#[test]
fn default_xdg_model_dir_prefers_xdg_data_home() {
    let env = env_fn(vec![
        env_pair("XDG_DATA_HOME", "/srv/data"),
        env_pair("HOME", "/home/dev"),
    ]);
    let dir = default_xdg_model_dir_with(&env).expect("env supplies both");
    assert_eq!(
        dir,
        PathBuf::from("/srv/data/brain/models/gliner2.5-multi-v1")
    );
}

#[test]
fn default_xdg_model_dir_falls_back_to_home_local_share() {
    let env = env_fn(vec![env_pair("HOME", "/home/dev")]);
    let dir = default_xdg_model_dir_with(&env).expect("HOME is set");
    assert_eq!(
        dir,
        PathBuf::from("/home/dev/.local/share/brain/models/gliner2.5-multi-v1")
    );
}

// ----- Real-inference smoke (operator-gated) ----------------------------
//
// Run with `BRAIN_NER_MODEL_PATH=/path/to/model cargo test \
//     -p brain-extractors --lib classifier::tests::real_inference -- \
//     --ignored --nocapture`.

#[test]
#[ignore = "requires BRAIN_NER_MODEL_PATH and an operator-provided classifier model"]
fn real_inference_returns_schema_findings_for_alice_and_paris() {
    let path = std::env::var_os("BRAIN_NER_MODEL_PATH").expect("installed classifier model path");
    let model = Arc::new(
        LocalClassifier::load(&ClassifierConfig::with_model_path(path.into())).expect("load"),
    );
    let ext = detector(model, DEFAULT_CLASSIFIER_THRESHOLD);
    let schema = entity_schema(&[("fixture:Person", "Person"), ("fixture:Place", "Place")]);
    let text = "Alice met Bob in Paris.";
    let result = detect(&ext, &schema, text).unwrap();
    let findings = result.value().as_slice();
    assert!(findings
        .iter()
        .any(|finding| finding.label == DetectionLabelId(0)
            && finding.span.slice(text) == Ok("Alice")));
    assert!(findings
        .iter()
        .any(|finding| finding.label == DetectionLabelId(1)
            && finding.span.slice(text) == Ok("Paris")));
}

#[test]
fn declared_prompts_do_not_filter_cited_surfaces_by_spelling() {
    let text = "EvalRun EvalRun-42";
    let model = Arc::new(LabelCaptureModel::new(vec![
        span("EvalRun", "EvalRun", 0, 0.98),
        span("EvalRun", "EvalRun-42", 8, 0.98),
    ]));
    let ext = detector(model, 0.5);
    let schema = entity_schema(&[("fixture:EvalRun", "EvalRun")]);
    let result = detect(&ext, &schema, text).unwrap();
    let surfaces: Vec<_> = result
        .value()
        .as_slice()
        .iter()
        .map(|finding| finding.span.slice(text).unwrap())
        .collect();
    assert_eq!(surfaces, ["EvalRun", "EvalRun-42"]);
}

#[test]
fn group_window_budget_refuses_dispatch_before_an_incomplete_attempt() {
    let model = Arc::new(LabelCaptureModel::new(Vec::new()));
    let ext = detector(model.clone(), 0.5);
    let schema = schema(
        1,
        &[
            (
                "referents",
                LabelGroupKind::Entity,
                &[("fixture:Person", "person name")],
            ),
            (
                "times",
                LabelGroupKind::TimeExpression,
                &[("when", "time expression")],
            ),
        ],
    );
    for limit in [0, 1] {
        assert_eq!(
            detect_with_budget(&ext, &schema, "Alice arrived.", limit),
            Err(DetectFailure::LimitExceeded)
        );
    }
    assert!(model.seen.lock().is_empty());
    assert!(detect_with_budget(&ext, &schema, "Alice arrived.", 2).is_ok());
    assert_eq!(model.seen.lock().len(), 2);
}
