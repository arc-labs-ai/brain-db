//! Local GLiNER2.5 boundary model and bounded classifier inference.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Instant;

use brain_core::bounds::CLASSIFIER_GEMM_SATURATION;
use candle_core::{DType, Device};
use gliner_rs::{model::BoundaryModel, ExtractOptions, OverlapPolicy, Schema, WordSplitter};
use serde::Deserialize;
use serde_json::Value;

use super::super::{config::ClassifierConfig, DEFAULT_MAX_SEQ_LEN};
use super::{
    classifier_limit, ClassifiedSpan, ClassifyBudget, ClassifyCompletion, ClassifyOutcome,
    ClassifyProgress, GroupFindings, GroupedClassifyOutcome, GroupedClassifyProgress,
    GroupedClassifyRequest, CLASSIFIER_MAX_INPUT_BYTES,
};
use crate::framework::extractor::ExtractorError;

const WEIGHTS: &str = super::super::WEIGHTS_FILE;
const CONFIG: &str = "config.json";
const ENCODER_CONFIG: &str = "encoder_config/config.json";
const TOKENIZER: &str = "tokenizer.json";
const CONFIG_LIMIT: u64 = 1024 * 1024;
const TOKENIZER_LIMIT: u64 = 64 * 1024 * 1024;
const WEIGHTS_HEADER_LIMIT: u64 = 16 * 1024 * 1024;
const MAX_WINDOW_BYTES: usize = 4096;
const MAX_WORD_BYTES: usize = 1024;
const OVERLAP_WORDS: usize = 32;
const MAX_PAIR_POSITIONS: usize = 2 * DEFAULT_MAX_SEQ_LEN * DEFAULT_MAX_SEQ_LEN;
const RESERVED_TEXT_TOKENS: usize = 32;

type Result<T> = std::result::Result<T, ExtractorError>;

pub struct BoundaryClassifier {
    model: BoundaryModel,
    fingerprint: String,
    progress_identity: String,
    max_tokens: usize,
    options: ExtractOptions,
}

impl BoundaryClassifier {
    pub fn load(config: &ClassifierConfig) -> Result<Self> {
        if !matches!(config.device, Device::Cpu) || !matches!(config.dtype, DType::F32 | DType::F16)
        {
            return Err(inference("GLiNER2.5 requires CPU F32 or F16"));
        }
        if !(0.0..=1.0).contains(&config.threshold) {
            return Err(inference(
                "classifier threshold must be finite and between 0 and 1",
            ));
        }
        if !(1..=DEFAULT_MAX_SEQ_LEN).contains(&config.max_seq_len) {
            return Err(inference(format!(
                "classifier sequence length must be between 1 and {DEFAULT_MAX_SEQ_LEN} tokens"
            )));
        }
        if !config.has_path() {
            return Err(ExtractorError::ModelNotFound {
                id: "model_path unset".into(),
            });
        }
        let dir = config.model_path();
        if !dir.is_dir() {
            return Err(ExtractorError::ModelNotFound {
                id: format!("not a directory: {}", dir.display()),
            });
        }

        let started = Instant::now();
        let expected_fingerprint = config.expected_model_fingerprint();
        let artifacts = Artifacts::open(dir)?;
        let dtype = artifacts.encoder_dtype;
        if config.dtype == DType::F16 && dtype != DType::F16 {
            return Err(inference(
                "GLiNER2.5 F16 requires a checkpoint with packed F16 encoder weights",
            ));
        }
        let canceled = AtomicBool::new(false);
        let construct = || {
            let model = artifacts.build()?;
            Ok::<_, ExtractorError>((model, started.elapsed().as_millis() as u64))
        };
        let digest = || {
            let start = Instant::now();
            let fingerprint = artifacts
                .fingerprint(&canceled)?
                .ok_or_else(|| inference("GLiNER2.5 fingerprint canceled"))?;
            Ok::<_, ExtractorError>((fingerprint, start.elapsed().as_millis() as u64))
        };
        let ((model, construction_ms), (fingerprint, fingerprint_ms)) = thread::scope(|scope| {
            if thread::available_parallelism().is_ok_and(|cpus| cpus.get() > 1) {
                if let Ok(worker) = thread::Builder::new()
                    .name("gliner-fingerprint".into())
                    .spawn_scoped(scope, digest)
                {
                    let model = construct();
                    if model.is_err() {
                        canceled.store(true, Ordering::Relaxed);
                    }
                    let fingerprint = worker.join();
                    return Ok::<_, ExtractorError>((
                        model?,
                        fingerprint
                            .map_err(|_| inference("GLiNER2.5 fingerprint worker panicked"))??,
                    ));
                }
            }
            Ok((construct()?, digest()?))
        })?;
        artifacts.verify()?;
        verify_model_identity(dir, expected_fingerprint, &fingerprint)?;
        let overlap_policy = model_overlap_policy(&model.config().boundary_head.overlap_policy)?;
        let progress_identity = progress_identity(
            &fingerprint,
            config.threshold,
            config.max_seq_len,
            &format!("{:?}", model.word_splitter()),
        );
        tracing::info!(
            target: "brain_extractors::classifier",
            model_dir = %dir.display(),
            fingerprint = %fingerprint,
            dtype = dtype.as_str(),
            construction_ms,
            fingerprint_ms,
            "loaded gliner classifier",
        );
        Ok(Self {
            model,
            fingerprint,
            progress_identity,
            max_tokens: config.max_seq_len,
            options: ExtractOptions {
                threshold: config.threshold,
                overlap_policy: Some(overlap_policy),
                include_confidence: true,
                include_spans: true,
                ..ExtractOptions::default()
            },
        })
    }

    pub fn version(&self) -> &str {
        &self.fingerprint
    }

    pub fn predict_grouped(
        &self,
        request: &mut GroupedClassifyRequest,
        budget: &ClassifyBudget,
    ) -> Result<GroupedClassifyOutcome> {
        let text = request.text();
        if text.trim().is_empty() {
            return Ok(GroupedClassifyOutcome::Complete(vec![
                Vec::new();
                request.groups().len()
            ]));
        }

        let mut state = GroupedClassifyProgress::resume(request, &self.progress_identity);
        let text = request.text();
        let mut remaining =
            request.max_findings() - state.groups.iter().map(Vec::len).sum::<usize>();
        for labels in &request.groups()[state.groups.len()..] {
            let mut findings = GroupFindings::new(remaining);
            for finding in std::mem::take(&mut state.pending.spans) {
                findings.push(finding)?;
            }
            let labels_ref: Vec<_> = labels.iter().map(|label| label.prompt.as_ref()).collect();
            let labels_ref = checked_labels(&labels_ref)?;
            let mut prompt_index = 0;
            let completion = visit_label_prompts(
                &labels_ref,
                self.max_tokens,
                Some(budget),
                |schema| self.encoded_len("", schema),
                |prompt, schema, _| {
                    let current_prompt = prompt_index;
                    prompt_index += 1;
                    if current_prompt < state.pending.prompt {
                        return Ok(ClassifyCompletion::Complete);
                    }
                    let mut window_index = 0;
                    let completion = visit_windows(
                        text,
                        self.model.word_splitter(),
                        self.max_tokens,
                        Some(budget),
                        |slice| self.encoded_len(slice, schema),
                        |range, _| {
                            let current_window = window_index;
                            window_index += 1;
                            if current_window >= state.pending.window {
                                if state.windows >= request.max_group_windows() {
                                    return Err(classifier_limit("classifier group windows"));
                                }
                                let slice = &text[range.clone()];
                                let result = self
                                    .model
                                    .extract(slice, schema, &self.options)
                                    .map_err(|error| {
                                        inference(format!("classifier inference: {error:#}"))
                                    })?;
                                visit_decoded_spans(
                                    result,
                                    prompt,
                                    slice,
                                    self.options.threshold,
                                    |label, start, end, score| {
                                        findings.push_span(
                                            labels,
                                            label,
                                            range.start + start,
                                            range.start + end,
                                            score,
                                            text,
                                        )
                                    },
                                )?;
                                state.windows += 1;
                                state.pending.window = window_index;
                            }
                            Ok(ClassifyCompletion::Complete)
                        },
                    )?;
                    if completion == ClassifyCompletion::Complete {
                        state.pending.prompt = prompt_index;
                        state.pending.window = 0;
                    }
                    Ok(completion)
                },
            )?;
            let findings = findings.finish();
            if completion == ClassifyCompletion::Partial {
                state.pending.spans = findings;
                return Ok(GroupedClassifyOutcome::Deferred(Some(state)));
            }
            remaining -= findings.len();
            state.groups.push(findings);
            state.pending = Default::default();
        }
        Ok(state.finish(budget))
    }

    pub fn predict_batch(&self, inputs: &[(&str, &[&str])]) -> Result<Vec<Vec<ClassifiedSpan>>> {
        Ok(self.predict_batch_within(inputs, None)?.into_spans())
    }

    pub fn predict_batch_within(
        &self,
        inputs: &[(&str, &[&str])],
        budget: Option<&ClassifyBudget>,
    ) -> Result<ClassifyOutcome> {
        let progress = vec![None; inputs.len()];
        self.predict_batch_resumable_within(inputs, &progress, budget)
    }

    pub fn predict_batch_resumable_within(
        &self,
        inputs: &[(&str, &[&str])],
        prior: &[Option<ClassifyProgress>],
        budget: Option<&ClassifyBudget>,
    ) -> Result<ClassifyOutcome> {
        if inputs.len() != prior.len() {
            return Err(inference(
                "classifier progress row count does not match inputs",
            ));
        }
        let mut output = vec![Vec::new(); inputs.len()];
        let mut next_label = vec![0usize; inputs.len()];
        let mut next_window = vec![0usize; inputs.len()];
        let mut finished = vec![false; inputs.len()];
        let mut row_prompt_counts = vec![0usize; inputs.len()];
        let mut truncated_inputs = 0;
        let width = inputs.len().clamp(1, CLASSIFIER_GEMM_SATURATION);
        let mut inferred_any = false;

        let mut groups = BTreeMap::<Vec<String>, Vec<usize>>::new();
        for (index, (text, labels)) in inputs.iter().enumerate() {
            if should_yield(budget, inferred_any) {
                break;
            }
            let prefix = classifier_prefix(text);
            let truncated = prefix.len() != text.len();
            truncated_inputs += usize::from(truncated);
            if labels.is_empty() || prefix.trim().is_empty() {
                finished[index] = true;
                continue;
            }
            if let Some(state) = prior[index]
                .as_ref()
                .filter(|state| state.matches(text, labels, &self.progress_identity))
            {
                output[index].extend_from_slice(state.spans());
                next_label[index] = state.next_label_group();
                next_window[index] = state.next_window();
            }
            let checked = checked_labels(labels)?;
            groups
                .entry(checked.into_iter().map(str::to_owned).collect())
                .or_default()
                .push(index);
        }

        for (label_names, row_ids) in groups {
            if should_yield(budget, inferred_any) {
                return Ok(partial_outcome(
                    inputs,
                    &output,
                    &next_label,
                    &next_window,
                    &finished,
                    truncated_inputs,
                    &self.progress_identity,
                ));
            }
            let labels: Vec<&str> = label_names.iter().map(String::as_str).collect();
            let mut prompt_labels = Vec::<Vec<String>>::new();
            visit_label_prompts(
                &labels,
                self.max_tokens,
                None,
                |schema| self.encoded_len("", schema),
                |prompt, _, _| {
                    prompt_labels.push(prompt.iter().map(|label| (*label).to_owned()).collect());
                    Ok(ClassifyCompletion::Complete)
                },
            )?;
            if should_yield(budget, inferred_any) {
                return Ok(partial_outcome(
                    inputs,
                    &output,
                    &next_label,
                    &next_window,
                    &finished,
                    truncated_inputs,
                    &self.progress_identity,
                ));
            }
            for &row in &row_ids {
                row_prompt_counts[row] = prompt_labels.len();
            }

            for (label_index, prompt_names) in prompt_labels.iter().enumerate() {
                if should_yield(budget, inferred_any) {
                    return Ok(partial_outcome(
                        inputs,
                        &output,
                        &next_label,
                        &next_window,
                        &finished,
                        truncated_inputs,
                        &self.progress_identity,
                    ));
                }
                let prompt: Vec<&str> = prompt_names.iter().map(String::as_str).collect();
                let schema = Schema::new().entities(prompt.iter().copied());
                let mut row_windows = Vec::<(usize, Vec<(Range<usize>, usize)>)>::new();
                for &row in &row_ids {
                    if next_label[row] > label_index {
                        continue;
                    }
                    let text = classifier_prefix(inputs[row].0);
                    let mut windows = Vec::new();
                    let completion = visit_windows(
                        text,
                        self.model.word_splitter(),
                        self.max_tokens,
                        None,
                        |slice| self.encoded_len(slice, &schema),
                        |range, tokens| {
                            windows.push((range, tokens));
                            Ok(ClassifyCompletion::Complete)
                        },
                    )?;
                    debug_assert_eq!(completion, ClassifyCompletion::Complete);
                    row_windows.push((row, windows));
                }

                for (row, windows) in &row_windows {
                    if windows.is_empty() {
                        next_label[*row] = label_index + 1;
                        next_window[*row] = 0;
                    }
                }

                let mut pending = Vec::new();
                let mut pending_tokens = 0usize;
                let mut completed_windows = Vec::<(usize, usize)>::new();
                for (row, windows) in &row_windows {
                    let start = if next_label[*row] == label_index {
                        next_window[*row]
                    } else {
                        0
                    };
                    for (window_index, (range, tokens)) in windows.iter().enumerate().skip(start) {
                        if should_yield(budget, inferred_any) {
                            return Ok(partial_outcome(
                                inputs,
                                &output,
                                &next_label,
                                &next_window,
                                &finished,
                                truncated_inputs,
                                &self.progress_identity,
                            ));
                        }
                        let padded = pending_tokens.max(*tokens);
                        if !padded_batch_fits(width, pending.len() + 1, padded) {
                            if should_yield(budget, inferred_any) {
                                return Ok(partial_outcome(
                                    inputs,
                                    &output,
                                    &next_label,
                                    &next_window,
                                    &finished,
                                    truncated_inputs,
                                    &self.progress_identity,
                                ));
                            }
                            self.infer_and_advance(
                                &pending,
                                &schema,
                                &prompt,
                                InferenceCursor {
                                    completed: &completed_windows,
                                    label_index,
                                    row_windows: &row_windows,
                                    next_label: &mut next_label,
                                    next_window: &mut next_window,
                                    output: &mut output,
                                },
                            )?;
                            inferred_any = true;
                            pending.clear();
                            completed_windows.clear();
                            pending_tokens = 0;
                            if should_yield(budget, inferred_any) {
                                return Ok(partial_outcome(
                                    inputs,
                                    &output,
                                    &next_label,
                                    &next_window,
                                    &finished,
                                    truncated_inputs,
                                    &self.progress_identity,
                                ));
                            }
                        }
                        pending_tokens = pending_tokens.max(*tokens);
                        pending.push((
                            *row,
                            window_index,
                            range.start,
                            &classifier_prefix(inputs[*row].0)[range.clone()],
                        ));
                        completed_windows.push((*row, window_index));
                    }
                }
                if should_yield(budget, inferred_any) {
                    return Ok(partial_outcome(
                        inputs,
                        &output,
                        &next_label,
                        &next_window,
                        &finished,
                        truncated_inputs,
                        &self.progress_identity,
                    ));
                }
                if !pending.is_empty() {
                    self.infer_and_advance(
                        &pending,
                        &schema,
                        &prompt,
                        InferenceCursor {
                            completed: &completed_windows,
                            label_index,
                            row_windows: &row_windows,
                            next_label: &mut next_label,
                            next_window: &mut next_window,
                            output: &mut output,
                        },
                    )?;
                    inferred_any = true;
                }
                for (row, windows) in &row_windows {
                    if next_label[*row] == label_index && next_window[*row] >= windows.len() {
                        next_label[*row] = label_index + 1;
                        next_window[*row] = 0;
                    }
                }
            }
            for &row in &row_ids {
                next_label[row] = prompt_labels.len();
                next_window[row] = 0;
                finished[row] = true;
            }
        }

        for row in 0..inputs.len() {
            if !finished[row]
                && row_prompt_counts[row] > 0
                && next_label[row] >= row_prompt_counts[row]
            {
                finished[row] = true;
            }
            merge_spans(&mut output[row]);
        }
        Ok(ClassifyOutcome::from_progress_rows(
            inputs.iter().enumerate().map(|(index, (text, labels))| {
                let state = (!finished[index]).then(|| {
                    ClassifyProgress::new(
                        text,
                        labels,
                        &self.progress_identity,
                        next_label[index],
                        next_window[index],
                        output[index].clone(),
                        classifier_prefix(text).len() != text.len(),
                    )
                });
                (output[index].clone(), state)
            }),
            truncated_inputs,
        ))
    }

    fn infer_and_advance(
        &self,
        windows: &[ClassifierWindow<'_>],
        schema: &Schema,
        labels: &[&str],
        cursor: InferenceCursor<'_>,
    ) -> Result<()> {
        infer_and_advance_with(windows, cursor, |texts| {
            let results = self
                .model
                .extract_batch(texts, schema, &self.options)
                .map_err(|error| inference(format!("GLiNER2.5 inference: {error:#}")))?;
            if results.len() != windows.len() {
                return Err(decode("GLiNER2.5 returned the wrong batch width"));
            }
            windows
                .iter()
                .zip(results)
                .map(|((_, _, _, text), value)| {
                    decode_spans(value, labels, text, 0, self.options.threshold)
                })
                .collect()
        })
    }

    fn encoded_len(&self, text: &str, schema: &Schema) -> Result<usize> {
        self.model
            .processor()
            .prepare(text, schema, None)
            .map(|prepared| prepared.input_ids.len())
            .map_err(|error| inference(format!("GLiNER2.5 tokenization: {error}")))
    }
}

type ClassifierWindow<'a> = (usize, usize, usize, &'a str);
type RowWindows = [(usize, Vec<(Range<usize>, usize)>)];

struct InferenceCursor<'a> {
    completed: &'a [(usize, usize)],
    label_index: usize,
    row_windows: &'a RowWindows,
    next_label: &'a mut [usize],
    next_window: &'a mut [usize],
    output: &'a mut [Vec<ClassifiedSpan>],
}

fn infer_and_advance_with(
    windows: &[ClassifierWindow<'_>],
    cursor: InferenceCursor<'_>,
    infer: impl FnOnce(&[&str]) -> Result<Vec<Vec<ClassifiedSpan>>>,
) -> Result<()> {
    if windows.is_empty() {
        return Ok(());
    }
    let texts: Vec<_> = windows.iter().map(|&(_, _, _, text)| text).collect();
    let results = infer(&texts)?;
    if results.len() != windows.len() {
        return Err(decode("GLiNER2.5 returned the wrong batch width"));
    }
    for ((row, _, offset, _), mut spans) in windows.iter().copied().zip(results) {
        for span in &mut spans {
            span.char_start += offset;
            span.char_end += offset;
        }
        cursor.output[row].extend(spans);
    }
    advance_cursors(
        cursor.completed,
        cursor.label_index,
        cursor.row_windows,
        cursor.next_label,
        cursor.next_window,
    );
    Ok(())
}

fn advance_cursors(
    completed: &[(usize, usize)],
    label_index: usize,
    row_windows: &RowWindows,
    next_label: &mut [usize],
    next_window: &mut [usize],
) {
    let mut max_by_row = BTreeMap::<usize, usize>::new();
    for &(row, window) in completed {
        max_by_row
            .entry(row)
            .and_modify(|max| *max = (*max).max(window))
            .or_insert(window);
    }
    for (row, last) in max_by_row {
        next_window[row] = last + 1;
        let count = row_windows
            .iter()
            .find(|(candidate, _)| *candidate == row)
            .map_or(0, |(_, windows)| windows.len());
        if next_window[row] >= count {
            next_label[row] = label_index + 1;
            next_window[row] = 0;
        } else {
            next_label[row] = label_index;
        }
    }
}

fn partial_outcome(
    inputs: &[(&str, &[&str])],
    spans: &[Vec<ClassifiedSpan>],
    next_label: &[usize],
    next_window: &[usize],
    finished: &[bool],
    truncated_inputs: usize,
    model: &str,
) -> ClassifyOutcome {
    ClassifyOutcome::from_progress_rows(
        inputs.iter().enumerate().map(|(index, (text, labels))| {
            let progress = (!finished[index]).then(|| {
                ClassifyProgress::new(
                    text,
                    labels,
                    model,
                    next_label[index],
                    next_window[index],
                    spans[index].clone(),
                    classifier_prefix(text).len() != text.len(),
                )
            });
            (spans[index].clone(), progress)
        }),
        truncated_inputs,
    )
}

struct Artifacts {
    files: [Artifact; 4],
    encoder_dtype: DType,
    dir: PathBuf,
}

impl Artifacts {
    fn open(dir: &Path) -> Result<Self> {
        let config = Artifact::open(dir, CONFIG, CONFIG_LIMIT)?;
        let encoder = Artifact::open(dir, ENCODER_CONFIG, CONFIG_LIMIT)?;
        let tokenizer = Artifact::open(dir, TOKENIZER, TOKENIZER_LIMIT)?;
        let weights = Artifact::open(dir, WEIGHTS, u64::MAX)?;
        let encoder_dtype = weights.encoder_dtype()?;
        let artifacts = Self {
            files: [config, encoder, tokenizer, weights],
            encoder_dtype,
            dir: dir.to_path_buf(),
        };
        artifacts.verify()?;
        Ok(artifacts)
    }

    fn build(&self) -> Result<BoundaryModel> {
        BoundaryModel::load(&self.dir, &Device::Cpu, self.encoder_dtype).map_err(|error| {
            inference(format!(
                "loading GLiNER2.5 checkpoint {}: {error:#}",
                self.dir.display()
            ))
        })
    }

    fn verify(&self) -> Result<()> {
        for file in &self.files {
            file.verify()?;
        }
        Ok(())
    }

    fn fingerprint(&self, canceled: &AtomicBool) -> Result<Option<String>> {
        let mut hash = model_hasher();
        let mut buffer = [0; 64 * 1024];
        for artifact in &self.files {
            let length = artifact.identity.len();
            hash_artifact_header(&mut hash, artifact.name, length);
            let mut file = &artifact.file;
            file.rewind().map_err(|error| artifact.error(error))?;
            let mut remaining = length;
            while remaining > 0 {
                if canceled.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                let count = remaining.min(buffer.len() as u64) as usize;
                file.read_exact(&mut buffer[..count])
                    .map_err(|error| artifact.error(error))?;
                hash.update(&buffer[..count]);
                remaining -= count as u64;
            }
        }
        Ok(Some(hash.finalize().to_hex()[..32].to_owned()))
    }
}

struct Artifact {
    name: &'static str,
    path: PathBuf,
    file: File,
    identity: fs::Metadata,
}

impl Artifact {
    fn open(dir: &Path, name: &'static str, limit: u64) -> Result<Self> {
        let path = dir.join(name);
        let initial = fs::metadata(&path).map_err(|error| artifact_open_error(&path, error))?;
        if !initial.is_file() {
            return Err(inference(format!(
                "{} must be a regular model file",
                path.display()
            )));
        }
        let file = File::open(&path).map_err(|error| artifact_open_error(&path, error))?;
        let identity = file
            .metadata()
            .map_err(|error| artifact_open_error(&path, error))?;
        if !same_artifact(&initial, &identity) {
            return Err(inference(format!(
                "{} changed while opening the model",
                path.display()
            )));
        }
        if identity.len() > limit {
            return Err(inference(format!(
                "{} exceeds {limit} bytes",
                path.display()
            )));
        }
        Ok(Self {
            name,
            path,
            file,
            identity,
        })
    }

    fn verify(&self) -> Result<()> {
        let current = fs::metadata(&self.path).map_err(|error| self.error(error))?;
        if !same_artifact(&self.identity, &current) {
            return Err(inference(format!(
                "{} changed while loading the model",
                self.path.display()
            )));
        }
        Ok(())
    }

    fn error(&self, error: impl std::fmt::Display) -> ExtractorError {
        inference(format!("reading {}: {error}", self.path.display()))
    }

    fn encoder_dtype(&self) -> Result<DType> {
        let mut file = &self.file;
        let mut length = [0; 8];
        file.read_exact(&mut length)
            .map_err(|error| self.error(error))?;
        let length = u64::from_le_bytes(length);
        if length > WEIGHTS_HEADER_LIMIT || length > self.identity.len().saturating_sub(8) {
            return Err(self.error("invalid SafeTensors header length"));
        }
        let mut header = vec![0; length as usize];
        file.read_exact(&mut header)
            .map_err(|error| self.error(error))?;
        let tensors: BTreeMap<String, Value> =
            serde_json::from_slice(&header).map_err(|error| self.error(error))?;
        let word_embeddings = tensors
            .get("encoder.embeddings.word_embeddings.weight")
            .and_then(|tensor| tensor.get("dtype"))
            .and_then(Value::as_str);
        match word_embeddings {
            Some("F32") => Ok(DType::F32),
            Some("F16") => {
                if tensors.iter().any(|(name, tensor)| {
                    name.starts_with("encoder.")
                        && matches!(
                            tensor.get("dtype").and_then(Value::as_str),
                            Some("F32" | "BF16" | "F64")
                        )
                }) {
                    return Err(self.error(
                        "packed F16 needs all floating-point encoder tensors stored as F16",
                    ));
                }
                Ok(DType::F16)
            }
            _ => Err(self.error("missing F32 or F16 encoder word embeddings")),
        }
    }
}

fn artifact_open_error(path: &Path, error: io::Error) -> ExtractorError {
    if error.kind() == io::ErrorKind::NotFound {
        ExtractorError::ModelNotFound {
            id: format!(
                "{} (install the GLiNER2.5 checkpoint with .devcontainer/bootstrap-model.sh --only ner)",
                path.display()
            ),
        }
    } else {
        inference(format!("opening {}: {error}", path.display()))
    }
}

fn same_artifact(before: &fs::Metadata, after: &fs::Metadata) -> bool {
    if !after.is_file()
        || before.len() != after.len()
        || before.modified().ok() != after.modified().ok()
    {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (before.dev(), before.ino()) == (after.dev(), after.ino())
    }
    #[cfg(not(unix))]
    {
        before.created().ok() == after.created().ok()
    }
}

fn model_hasher() -> blake3::Hasher {
    blake3::Hasher::new_derive_key("Arc Labs Brain DB GLiNER2.5 model fingerprint")
}

fn verify_model_identity(dir: &Path, expected: Option<&'static str>, actual: &str) -> Result<()> {
    if let Some(expected) = expected.filter(|expected| *expected != actual) {
        return Err(ExtractorError::ModelIdentityMismatch {
            path: dir.to_owned(),
            expected,
            actual: actual.to_owned(),
        });
    }
    Ok(())
}

fn model_overlap_policy(value: &str) -> Result<OverlapPolicy> {
    value
        .parse()
        .map_err(|error| inference(format!("invalid GLiNER2.5 model configuration: {error}")))
}

fn hash_artifact_header(hash: &mut blake3::Hasher, name: &str, length: u64) {
    hash.update(&(name.len() as u64).to_le_bytes());
    hash.update(name.as_bytes());
    hash.update(&length.to_le_bytes());
}

#[cfg(test)]
fn artifact_fingerprint<'a>(
    files: impl IntoIterator<Item = (&'a str, &'a [u8])>,
    canceled: &AtomicBool,
) -> Option<String> {
    let mut hash = model_hasher();
    for (name, bytes) in files {
        hash_artifact_header(&mut hash, name, bytes.len() as u64);
        for chunk in bytes.chunks(64 * 1024) {
            if canceled.load(Ordering::Relaxed) {
                return None;
            }
            hash.update(chunk);
        }
    }
    Some(hash.finalize().to_hex()[..32].to_owned())
}

fn checked_labels<'a>(labels: &[&'a str]) -> Result<Vec<&'a str>> {
    let mut seen = BTreeSet::new();
    let mut unique = Vec::with_capacity(labels.len());
    for &label in labels {
        if label.trim().is_empty() || label.len() > MAX_WORD_BYTES {
            return Err(inference(format!(
                "classifier labels must be nonempty and at most {MAX_WORD_BYTES} bytes"
            )));
        }
        if seen.insert(label) {
            unique.push(label);
        }
    }
    Ok(unique)
}

fn classifier_prefix(text: &str) -> &str {
    if text.len() <= CLASSIFIER_MAX_INPUT_BYTES {
        return text;
    }
    let end = text.floor_char_boundary(CLASSIFIER_MAX_INPUT_BYTES);
    let prefix = &text[..end];
    if text[end..].starts_with(char::is_whitespace) {
        return prefix;
    }
    let word_end = prefix.rfind(char::is_whitespace).unwrap_or(end);
    &text[..word_end]
}

fn budget_spent(budget: Option<&ClassifyBudget>) -> bool {
    budget.is_some_and(ClassifyBudget::is_spent)
}

fn should_yield(budget: Option<&ClassifyBudget>, inferred_any: bool) -> bool {
    inferred_any && budget_spent(budget)
}

fn progress_identity(weights: &str, threshold: f32, max_tokens: usize, splitter: &str) -> String {
    let mut hasher = blake3::Hasher::new_derive_key("Brain classifier inference identity");
    for part in [weights.as_bytes(), splitter.as_bytes()] {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.update(&threshold.to_bits().to_le_bytes());
    hasher.update(&(max_tokens as u64).to_le_bytes());
    hasher.update(&(CLASSIFIER_MAX_INPUT_BYTES as u64).to_le_bytes());
    hasher.update(&(MAX_WINDOW_BYTES as u64).to_le_bytes());
    hasher.update(&(MAX_WORD_BYTES as u64).to_le_bytes());
    hasher.update(&(OVERLAP_WORDS as u64).to_le_bytes());
    hasher.finalize().to_hex().to_string()
}

fn visit_label_prompts<'a>(
    labels: &[&'a str],
    max_tokens: usize,
    budget: Option<&ClassifyBudget>,
    encoded_len: impl Fn(&Schema) -> Result<usize>,
    mut visit: impl FnMut(&[&'a str], &Schema, bool) -> Result<ClassifyCompletion>,
) -> Result<ClassifyCompletion> {
    let allowance = max_tokens - (max_tokens / 4).clamp(1, RESERVED_TEXT_TOKENS);
    let mut kept = Vec::new();
    let mut schema = Schema::new();
    for &label in labels {
        if budget_spent(budget) {
            return Ok(ClassifyCompletion::Partial);
        }
        kept.push(label);
        let extended = Schema::new().entities(kept.iter().copied());
        if encoded_len(&extended)? <= allowance {
            schema = extended;
            continue;
        }
        kept.pop();
        if !kept.is_empty() {
            if visit(&kept, &schema, false)? == ClassifyCompletion::Partial {
                return Ok(ClassifyCompletion::Partial);
            }
            kept.clear();
        }
        if budget_spent(budget) {
            return Ok(ClassifyCompletion::Partial);
        }
        schema = Schema::new().entities([label]);
        if encoded_len(&schema)? > allowance {
            return Err(inference(format!("classifier label {label:?} leaves no room for text in the {max_tokens}-token window")));
        }
        kept.push(label);
    }
    if !kept.is_empty() {
        return visit(&kept, &schema, true);
    }
    Ok(ClassifyCompletion::Complete)
}

fn visit_windows(
    text: &str,
    splitter: WordSplitter,
    max_tokens: usize,
    budget: Option<&ClassifyBudget>,
    encoded_len: impl Fn(&str) -> Result<usize>,
    mut on_window: impl FnMut(Range<usize>, usize) -> Result<ClassifyCompletion>,
) -> Result<ClassifyCompletion> {
    if budget_spent(budget) {
        return Ok(ClassifyCompletion::Partial);
    }
    let mut visit = |range, tokens| {
        if budget_spent(budget) {
            return Ok(ClassifyCompletion::Partial);
        }
        on_window(range, tokens)
    };
    if text.len() <= MAX_WORD_BYTES {
        let tokens = encoded_len(text)?;
        if tokens <= max_tokens {
            return visit(0..text.len(), tokens);
        }
    }
    let mut cursor = 0;
    while cursor < text.len() {
        if budget_spent(budget) {
            return Ok(ClassifyCompletion::Partial);
        }
        let remaining = text[cursor..].trim_start();
        cursor = text.len() - remaining.len();
        if remaining.is_empty() {
            break;
        }
        // Look ahead far enough for any allowed word that starts in the page.
        let end = remaining
            .floor_char_boundary(remaining.len().min(MAX_WINDOW_BYTES + MAX_WORD_BYTES + 3));
        let complete = end == remaining.len();
        let words = splitter.split(&remaining[..end], false);
        let count = if complete {
            words.len()
        } else {
            words.partition_point(|word| word.byte_start < MAX_WINDOW_BYTES)
        };
        let words = &words[..count];
        let word_limit = words
            .iter()
            .position(|word| word.byte_end - word.byte_start > MAX_WORD_BYTES)
            .unwrap_or(words.len());
        let (whole_words, tail) = words.split_at(word_limit);
        let Some(last) = words.last() else {
            return Err(inference("classifier could not split the text into words"));
        };
        let mut next = 0;
        while next < whole_words.len() {
            let start = next;
            let first_byte = whole_words[start].byte_start;
            let available =
                &whole_words[start..start.saturating_add(max_tokens).min(whole_words.len())];
            let mut count =
                available.partition_point(|word| word.byte_end - first_byte <= MAX_WINDOW_BYTES);
            let overlap = loop {
                if budget_spent(budget) {
                    return Ok(ClassifyCompletion::Partial);
                }
                let range = cursor + first_byte..cursor + available[count - 1].byte_end;
                let tokens = encoded_len(&text[range.clone()])?;
                if tokens <= max_tokens {
                    if visit(range, tokens)? == ClassifyCompletion::Partial {
                        return Ok(ClassifyCompletion::Partial);
                    }
                    break OVERLAP_WORDS.min(count / 2);
                }
                if count == 1 {
                    if visit_word_pieces(text, range, max_tokens, budget, &encoded_len, &mut visit)?
                        == ClassifyCompletion::Partial
                    {
                        return Ok(ClassifyCompletion::Partial);
                    }
                    break 0;
                }
                count /= 2;
            };
            next = start + count - overlap;
            if start + count == whole_words.len() {
                break;
            }
        }
        if let Some(word) = tail.first() {
            if visit_word_pieces(
                text,
                cursor + word.byte_start..cursor + word.byte_end,
                max_tokens,
                budget,
                &encoded_len,
                &mut visit,
            )? == ClassifyCompletion::Partial
            {
                return Ok(ClassifyCompletion::Partial);
            }
            // A clipped word ends at this page boundary. The next page
            // starts at the first unvisited byte of its continuation.
            cursor += word.byte_end;
        } else if complete {
            break;
        } else {
            cursor += whole_words
                .get(next)
                .map_or(last.byte_end, |word| word.byte_start);
        }
    }
    Ok(ClassifyCompletion::Complete)
}

fn visit_word_pieces(
    text: &str,
    word: Range<usize>,
    max_tokens: usize,
    budget: Option<&ClassifyBudget>,
    encoded_len: &impl Fn(&str) -> Result<usize>,
    visit: &mut impl FnMut(Range<usize>, usize) -> Result<ClassifyCompletion>,
) -> Result<ClassifyCompletion> {
    let mut start = word.start;
    while start < word.end {
        let scalar_end = text.ceil_char_boundary(start + 1);
        let mut end = start + (word.end - start).min(MAX_WORD_BYTES);
        loop {
            if budget_spent(budget) {
                return Ok(ClassifyCompletion::Partial);
            }
            end = text.floor_char_boundary(end);
            let tokens = encoded_len(&text[start..end])?;
            if tokens <= max_tokens {
                if visit(start..end, tokens)? == ClassifyCompletion::Partial {
                    return Ok(ClassifyCompletion::Partial);
                }
                start = end;
                break;
            }
            if end == scalar_end {
                return Err(inference(format!(
                    "classifier text at byte {start} cannot fit one Unicode scalar in the {max_tokens}-token window"
                )));
            }
            end = scalar_end.max(start + (end - start) / 2);
        }
    }
    Ok(ClassifyCompletion::Complete)
}

fn padded_batch_fits(width: usize, rows: usize, tokens: usize) -> bool {
    rows <= width && rows * tokens * tokens <= MAX_PAIR_POSITIONS
}

#[derive(Deserialize)]
struct RawEntities {
    entities: BTreeMap<String, Vec<RawSpan>>,
}

#[derive(Deserialize)]
struct RawSpan {
    start: usize,
    end: usize,
    text: String,
    confidence: f32,
}

fn decode_spans(
    value: Value,
    labels: &[&str],
    text: &str,
    offset: usize,
    threshold: f32,
) -> Result<Vec<ClassifiedSpan>> {
    let mut spans = Vec::new();
    visit_decoded_spans(
        value,
        labels,
        text,
        threshold,
        |label, start, end, confidence| {
            spans.push(ClassifiedSpan {
                label: label.to_owned(),
                text: text[start..end].to_owned(),
                char_start: offset + start,
                char_end: offset + end,
                confidence,
            });
            Ok(())
        },
    )?;
    Ok(spans)
}

fn visit_decoded_spans(
    value: Value,
    labels: &[&str],
    text: &str,
    threshold: f32,
    mut visit: impl FnMut(&str, usize, usize, f32) -> Result<()>,
) -> Result<()> {
    let raw: RawEntities = serde_json::from_value(value)
        .map_err(|error| decode(format!("invalid GLiNER2.5 prediction: {error}")))?;
    if raw.entities.len() != labels.len()
        || raw
            .entities
            .keys()
            .any(|name| !labels.contains(&name.as_str()))
    {
        return Err(decode("GLiNER2.5 returned unexpected entity labels"));
    }
    let offsets = (!text.is_ascii()).then(|| {
        text.char_indices()
            .map(|(byte, _)| byte)
            .chain([text.len()])
            .collect::<Vec<_>>()
    });
    let as_byte = |index| match &offsets {
        Some(offsets) => offsets.get(index).copied(),
        None => (index <= text.len()).then_some(index),
    };
    let codepoints = offsets
        .as_ref()
        .map_or(text.len(), |offsets| offsets.len() - 1);
    for (label, entities) in raw.entities {
        for entity in entities {
            if !(0.0..=1.0).contains(&entity.confidence) {
                return Err(decode("GLiNER2.5 returned an invalid confidence"));
            }
            let appended = entity.end == codepoints + 1 && !text.ends_with(['.', '!', '?']);
            if appended && entity.start == codepoints && entity.text == "." {
                continue;
            }
            let (end, surface) = if appended {
                (codepoints, entity.text.strip_suffix('.'))
            } else {
                (entity.end, Some(entity.text.as_str()))
            };
            let (start, end) = as_byte(entity.start)
                .zip(as_byte(end))
                .filter(|&(start, end)| {
                    start < end && surface.is_some() && text.get(start..end) == surface
                })
                .ok_or_else(|| {
                    decode(format!(
                        "GLiNER2.5 returned an invalid span {}..{}",
                        entity.start, entity.end
                    ))
                })?;
            if entity.confidence >= threshold {
                visit(&label, start, end, entity.confidence)?;
            }
        }
    }
    Ok(())
}

fn merge_spans(spans: &mut Vec<ClassifiedSpan>) {
    spans.sort_unstable_by(|left, right| {
        left.label
            .cmp(&right.label)
            .then_with(|| right.confidence.total_cmp(&left.confidence))
            .then_with(|| (left.char_start, left.char_end).cmp(&(right.char_start, right.char_end)))
    });
    let mut label = String::new();
    let mut kept = BTreeMap::new();
    spans.retain(|span| {
        if label != span.label {
            label.clone_from(&span.label);
            kept.clear();
        }
        if kept
            .range(..span.char_end)
            .next_back()
            .is_some_and(|(_, &end)| end > span.char_start)
        {
            return false;
        }
        kept.insert(span.char_start, span.char_end);
        true
    });
    spans.sort_unstable_by(|left, right| {
        (left.char_start, left.char_end, &left.label).cmp(&(
            right.char_start,
            right.char_end,
            &right.label,
        ))
    });
}

fn inference(reason: impl Into<String>) -> ExtractorError {
    ExtractorError::InferenceFailed {
        reason: reason.into(),
    }
}

fn decode(reason: impl Into<String>) -> ExtractorError {
    ExtractorError::OutputDecodeFailed {
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn classifier_cap_bounds_window_count_at_two_input_sizes() {
        let word = format!("{} ", "x".repeat(63));
        let count_windows = |bytes| {
            let text = word.repeat(bytes / word.len());
            let prefix = classifier_prefix(&text);
            assert!(prefix.len() < text.len());
            let mut windows = 0;
            let completion = visit_windows(
                prefix,
                WordSplitter::Whitespace,
                64,
                None,
                |slice| Ok(slice.split_whitespace().count()),
                |range, _| {
                    assert!(range.end <= CLASSIFIER_MAX_INPUT_BYTES);
                    windows += 1;
                    Ok(ClassifyCompletion::Complete)
                },
            )
            .unwrap();
            assert_eq!(completion, ClassifyCompletion::Complete);
            windows
        };
        let windows = count_windows(1024 * 1024);
        // The fixture packs 64 words per full window with at most 32 words of overlap.
        assert!((1..=32).contains(&windows));
        assert_eq!(windows, count_windows(2 * 1024 * 1024));
    }

    #[test]
    fn classifier_expired_budget_skips_tokenization() {
        let budget = ClassifyBudget::new(Instant::now(), Arc::new(AtomicBool::new(false)));
        let completion = visit_windows(
            "Alice",
            WordSplitter::Whitespace,
            64,
            Some(&budget),
            |_| panic!("an expired budget must skip tokenization"),
            |_, _| panic!("an expired budget must skip every window"),
        )
        .unwrap();
        assert_eq!(completion, ClassifyCompletion::Partial);
    }

    #[test]
    fn classifier_cancel_stops_between_windows() {
        let cancel = Arc::new(AtomicBool::new(false));
        let budget = ClassifyBudget::new(Instant::now() + Duration::from_secs(60), cancel.clone());
        let text = "Alice ".repeat(2000);
        let mut windows = 0;
        let completion = visit_windows(
            &text,
            WordSplitter::Whitespace,
            64,
            Some(&budget),
            |slice| Ok(slice.split_whitespace().count()),
            |_, _| {
                windows += 1;
                cancel.store(true, Ordering::Relaxed);
                Ok(ClassifyCompletion::Complete)
            },
        )
        .unwrap();
        assert_eq!(windows, 1);
        assert_eq!(completion, ClassifyCompletion::Partial);
    }

    #[test]
    fn classifier_resume_contract_cursor_skips_completed_windows() {
        let row_windows = vec![(0, vec![(0..1, 2), (1..2, 2), (2..3, 2)])];
        let mut next_label = [0];
        let mut next_window = [0];

        advance_cursors(
            &[(0, 0), (0, 1)],
            0,
            &row_windows,
            &mut next_label,
            &mut next_window,
        );
        assert_eq!(next_label, [0]);
        assert_eq!(next_window, [2]);
        let remaining: Vec<_> = row_windows[0]
            .1
            .iter()
            .enumerate()
            .skip(next_window[0])
            .collect();
        assert_eq!(remaining.len(), 1);
        assert_eq!(
            remaining[0].0, 2,
            "completed windows must not be scheduled again"
        );

        advance_cursors(
            &[(0, 2)],
            0,
            &row_windows,
            &mut next_label,
            &mut next_window,
        );
        assert_eq!(next_label, [1]);
        assert_eq!(next_window, [0]);
    }

    #[test]
    fn classifier_progress_identity_binds_every_inference_option() {
        let original = progress_identity("weights", 0.75, 384, "Whitespace");
        assert_ne!(
            original,
            progress_identity("other-weights", 0.75, 384, "Whitespace")
        );
        assert_ne!(
            original,
            progress_identity("weights", 0.80, 384, "Whitespace")
        );
        assert_ne!(
            original,
            progress_identity("weights", 0.75, 256, "Whitespace")
        );
        assert_ne!(original, progress_identity("weights", 0.75, 384, "Unicode"));
    }

    #[test]
    fn resumable_inference_preserves_output_when_preparation_and_inference_spend_budget() {
        let text = "Alice ".repeat(1_000);
        let cancel = Arc::new(AtomicBool::new(false));
        let budget = ClassifyBudget::new(Instant::now() + Duration::from_secs(60), cancel.clone());
        let mut prepared = Vec::new();
        let completion = visit_windows(
            &text,
            WordSplitter::Whitespace,
            64,
            None,
            |slice| {
                cancel.store(true, Ordering::Relaxed);
                Ok(slice.split_whitespace().count())
            },
            |range, tokens| {
                prepared.push((range, tokens));
                Ok(ClassifyCompletion::Complete)
            },
        )
        .unwrap();
        assert_eq!(completion, ClassifyCompletion::Complete);
        assert!(
            cancel.load(Ordering::Relaxed),
            "the budget expires in preparation"
        );
        assert!(!should_yield(Some(&budget), false));
        assert!(prepared.len() > 1);

        let row_windows = vec![(0, prepared.clone())];
        let mut resumed_spans = vec![Vec::new()];
        let mut resumed_label = [0];
        let mut resumed_window = [0];
        let mut inferred = Vec::new();

        let first = [(0, 0, prepared[0].0.start, &text[prepared[0].0.clone()])];
        infer_and_advance_with(
            &first,
            InferenceCursor {
                completed: &[(0, 0)],
                label_index: 0,
                row_windows: &row_windows,
                next_label: &mut resumed_label,
                next_window: &mut resumed_window,
                output: &mut resumed_spans,
            },
            |texts| {
                inferred.push(texts[0].to_owned());
                cancel.store(true, Ordering::Relaxed);
                Ok(texts
                    .iter()
                    .map(|text| vec![synthetic_span(text)])
                    .collect())
            },
        )
        .unwrap();
        assert!(
            cancel.load(Ordering::Relaxed),
            "the budget also expires in inference"
        );
        assert!(should_yield(Some(&budget), true));
        assert_eq!(resumed_window, [1]);
        cancel.store(false, Ordering::Relaxed);

        let rest: Vec<_> = prepared
            .iter()
            .enumerate()
            .skip(resumed_window[0])
            .map(|(index, (range, _))| (0, index, range.start, &text[range.clone()]))
            .collect();
        let completed: Vec<_> = rest.iter().map(|(_, index, _, _)| (0, *index)).collect();
        infer_and_advance_with(
            &rest,
            InferenceCursor {
                completed: &completed,
                label_index: 0,
                row_windows: &row_windows,
                next_label: &mut resumed_label,
                next_window: &mut resumed_window,
                output: &mut resumed_spans,
            },
            |texts| {
                inferred.extend(texts.iter().map(|text| (*text).to_owned()));
                Ok(texts
                    .iter()
                    .map(|text| vec![synthetic_span(text)])
                    .collect())
            },
        )
        .unwrap();

        let all: Vec<_> = prepared
            .iter()
            .enumerate()
            .map(|(index, (range, _))| (0, index, range.start, &text[range.clone()]))
            .collect();
        let all_completed: Vec<_> = all.iter().map(|(_, index, _, _)| (0, *index)).collect();
        let mut uninterrupted = vec![Vec::new()];
        let mut full_label = [0];
        let mut full_window = [0];
        infer_and_advance_with(
            &all,
            InferenceCursor {
                completed: &all_completed,
                label_index: 0,
                row_windows: &row_windows,
                next_label: &mut full_label,
                next_window: &mut full_window,
                output: &mut uninterrupted,
            },
            |texts| {
                Ok(texts
                    .iter()
                    .map(|text| vec![synthetic_span(text)])
                    .collect())
            },
        )
        .unwrap();

        assert_eq!(resumed_spans, uninterrupted);
        let expected_windows: Vec<_> = prepared
            .iter()
            .map(|(range, _)| text[range.clone()].to_owned())
            .collect();
        assert_eq!(inferred, expected_windows);
        assert_eq!(resumed_label, [1]);
        assert_eq!(resumed_window, [0]);
    }

    fn synthetic_span(text: &str) -> ClassifiedSpan {
        ClassifiedSpan {
            label: "Person".into(),
            text: text.to_owned(),
            char_start: 0,
            char_end: text.len(),
            confidence: 0.9,
        }
    }

    /// One expected word: surface text, lowercased text, byte start, byte
    /// end, char start, char end.
    type ExpectedWord = (&'static str, &'static str, usize, usize, usize, usize);

    #[test]
    fn classifier_word_splitter_preserves_script_offsets() {
        let cases: &[(&str, &[ExpectedWord])] = &[
            (" A\u{301} ", &[("A\u{301}", "a\u{301}", 1, 4, 1, 3)]),
            (
                " क\u{94d}\u{200d}ष-क\u{94d}\u{200c}ष ",
                &[(
                    "क\u{94d}\u{200d}ष-क\u{94d}\u{200c}ष",
                    "क\u{94d}\u{200d}ष-क\u{94d}\u{200c}ष",
                    1,
                    26,
                    1,
                    10,
                )],
            ),
            (" 北京 ", &[("北京", "北京", 1, 7, 1, 3)]),
            (
                " 👩\u{200d}💻 ",
                &[
                    ("👩", "👩", 1, 5, 1, 2),
                    ("\u{200d}", "\u{200d}", 5, 8, 2, 3),
                    ("💻", "💻", 8, 12, 3, 4),
                ],
            ),
        ];

        for &(source, expected) in cases {
            for lower in [false, true] {
                let words = WordSplitter::Whitespace.split(source, lower);
                assert_eq!(words.len(), expected.len(), "{source:?}");
                for (word, &(surface, lowered, start, end, char_start, char_end)) in
                    words.iter().zip(expected)
                {
                    assert_eq!(word.text, if lower { lowered } else { surface });
                    assert_eq!((word.byte_start, word.byte_end), (start, end));
                    assert_eq!((word.char_start, word.char_end), (char_start, char_end));
                    assert_eq!(source.get(start..end), Some(surface));
                    assert_eq!(
                        source
                            .chars()
                            .skip(char_start)
                            .take(char_end - char_start)
                            .collect::<String>(),
                        surface
                    );
                }
            }
        }
    }

    #[test]
    fn classifier_short_input_keeps_its_window() {
        let text = "près de Paris";
        let prefix = classifier_prefix(text);
        assert_eq!(prefix, text);
        let mut windows = Vec::new();
        let completion = visit_windows(
            prefix,
            WordSplitter::Whitespace,
            64,
            None,
            |slice| Ok(slice.split_whitespace().count()),
            |range, _| {
                windows.push(range);
                Ok(ClassifyCompletion::Complete)
            },
        )
        .unwrap();
        assert_eq!(completion, ClassifyCompletion::Complete);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0], 0..text.len());
    }

    #[test]
    fn classifier_cap_prefers_word_boundaries_and_preserves_utf8() {
        let word = "x".repeat(CLASSIFIER_MAX_INPUT_BYTES - 4);
        let text = format!("{word} café");
        assert_eq!(classifier_prefix(&text), word);

        let prefix = "x".repeat(CLASSIFIER_MAX_INPUT_BYTES - 1);
        let text = format!("{prefix}éclair");
        assert_eq!(classifier_prefix(&text), prefix);
    }

    #[test]
    fn windows_cover_the_tail_with_overlap_without_exceeding_the_encoded_limit() {
        let text = format!("{}last", "mø ".repeat(2000));
        let tokens = |text: &str| Ok(5 + 2 * text.split_whitespace().count());
        let mut windows = Vec::new();
        visit_windows(
            &text,
            WordSplitter::Whitespace,
            17,
            None,
            tokens,
            |window, measured| {
                assert!(measured <= 17);
                assert_eq!(tokens(&text[window.clone()]).unwrap(), measured);
                windows.push(window);
                Ok(ClassifyCompletion::Complete)
            },
        )
        .unwrap();
        assert_eq!(windows[0].start, 0);
        assert!(windows
            .windows(2)
            .all(|pair| pair[0].start < pair[1].start && pair[1].start < pair[0].end));
        assert!(text[windows.pop().unwrap()].ends_with("last"));
    }

    #[test]
    fn covers_byte_oversized_words_and_punctuation_across_pages() {
        let atom = "aé𐐷".repeat(2 * MAX_WINDOW_BYTES / 7);
        let text = format!("près {atom}:Paris");
        let atom_start = "près ".len();
        let atom_end = atom_start + atom.len();
        let mut windows = Vec::new();
        visit_windows(
            &text,
            WordSplitter::Whitespace,
            32,
            None,
            |_| Ok(20),
            |window, _| {
                windows.push(window);
                Ok(ClassifyCompletion::Complete)
            },
        )
        .unwrap();
        assert_eq!(&text[windows.first().unwrap().clone()], "près");
        assert_eq!(&text[windows.last().unwrap().clone()], ":Paris");
        let mut next = atom_start;
        for window in &windows[1..windows.len() - 1] {
            assert_eq!(window.start, next);
            assert!(window.len() <= MAX_WORD_BYTES);
            next = window.end;
        }
        assert_eq!(next, atom_end);
        assert_window_coverage(&text, &windows);
    }

    #[test]
    fn covers_a_token_oversized_word_with_bounded_utf8_prefixes() {
        let atom = "é𐐷".repeat(70);
        let text = format!("près ({atom})Paris");
        assert!(text.len() <= MAX_WORD_BYTES);
        let encoded_len = |slice: &str| Ok(7 + slice.chars().count());
        let mut windows = Vec::new();
        visit_windows(
            &text,
            WordSplitter::Whitespace,
            20,
            None,
            encoded_len,
            |window, tokens| {
                assert!(tokens <= 20);
                assert_eq!(tokens, encoded_len(&text[window.clone()])?);
                windows.push(window);
                Ok(ClassifyCompletion::Complete)
            },
        )
        .unwrap();
        assert!(windows.len() > 2);
        assert!(text[windows.last().unwrap().clone()].ends_with(")Paris"));
        assert_window_coverage(&text, &windows);
    }

    #[test]
    fn refuses_one_scalar_at_its_source_byte_offset_when_it_cannot_fit() {
        let text = "près 🧪";
        let mut visited = Vec::new();
        let result = visit_windows(
            text,
            WordSplitter::Whitespace,
            16,
            None,
            |slice| Ok(if slice.contains('🧪') { 17 } else { 6 }),
            |window, _| {
                visited.push(window);
                Ok(ClassifyCompletion::Complete)
            },
        );
        let whole = 0.."près".len();
        assert_eq!(visited, [whole]);
        assert_eq!(
            result,
            Err(inference(
                "classifier text at byte 6 cannot fit one Unicode scalar in the 16-token window"
            ))
        );
    }

    fn assert_window_coverage(text: &str, windows: &[Range<usize>]) {
        for window in windows {
            assert!(!window.is_empty() && window.len() <= MAX_WINDOW_BYTES);
            assert!(text.get(window.clone()).is_some());
        }
        for (offset, scalar) in text
            .char_indices()
            .filter(|(_, scalar)| !scalar.is_whitespace())
        {
            assert!(
                windows.iter().any(
                    |window| window.start <= offset && offset + scalar.len_utf8() <= window.end
                ),
                "source byte {offset} was not visited"
            );
        }
    }

    #[test]
    fn prompts_preserve_all_schema_labels_in_order_under_the_token_budget() {
        let labels: Vec<_> = (0..70)
            .map(|index| format!("long entity classification label {index:02}"))
            .collect();
        let labels: Vec<_> = labels.iter().map(String::as_str).collect();
        let tokens = |schema: &Schema| Ok(12 + 8 * schema.entities.len());
        let mut prompts = Vec::new();
        visit_label_prompts(&labels, 384, None, tokens, |group, schema, _| {
            assert!(tokens(schema).unwrap() <= 384 - RESERVED_TEXT_TOKENS);
            assert!(group
                .iter()
                .copied()
                .eq(schema.entities.iter().map(|spec| spec.name.as_str())));
            prompts.push(group.to_vec());
            Ok(ClassifyCompletion::Complete)
        })
        .unwrap();
        assert!(prompts.len() > 1);
        assert_eq!(prompts.into_iter().flatten().collect::<Vec<_>>(), labels);
        let ordinary = [
            "Person",
            "Organization",
            "Project",
            "Event",
            "Place",
            "Concept",
        ];
        let mut calls = 0;
        visit_label_prompts(&ordinary, 384, None, tokens, |group, _, _| {
            calls += 1;
            assert_eq!(group, &ordinary);
            Ok(ClassifyCompletion::Complete)
        })
        .unwrap();
        assert_eq!(calls, 1);
    }

    #[test]
    fn batch_budget_accounts_for_padding_and_caller_width() {
        assert!(padded_batch_fits(8, 2, 384));
        assert!(!padded_batch_fits(8, 3, 384));
        assert!(padded_batch_fits(8, 8, 192));
        assert!(!padded_batch_fits(8, 8, 193));
        assert!(!padded_batch_fits(4, 5, 32));
    }

    #[test]
    fn checks_exact_utf8_ranges_and_only_clamps_the_synthetic_terminal_period() {
        let value = |label: &str, end: usize, text: &str, confidence: f32| {
            json!({ "entities": {
                (label): [{"start": 2, "end": end, "text": text, "confidence": confidence}]
            }})
        };
        let labels = ["Person"];
        let synthetic_dot = json!({ "start": 6, "end": 7, "text": ".", "confidence": 0.9 });
        let mut with_sibling = value("Person", 7, "José.", 0.8);
        with_sibling["entities"]["Person"]
            .as_array_mut()
            .unwrap()
            .insert(0, synthetic_dot.clone());
        let clamped = decode_spans(with_sibling, &labels, "🧪 José", 30, 0.5).unwrap();
        assert_eq!(clamped.len(), 1);
        assert_eq!((clamped[0].char_start, clamped[0].char_end), (35, 40));
        assert_eq!(clamped[0].text, "José");
        let original_dot = decode_spans(
            value("Person", 7, "José.", 0.8),
            &labels,
            "🧪 José.",
            0,
            0.5,
        )
        .unwrap();
        assert_eq!(original_dot[0].text, "José.");
        let standalone_dot = json!({"entities": {"Person": [synthetic_dot.clone()]}});
        let original_dot = decode_spans(standalone_dot, &labels, "🧪 José.", 0, 0.5).unwrap();
        assert_eq!(
            (original_dot[0].char_start, original_dot[0].char_end),
            (10, 11)
        );
        assert_eq!(original_dot[0].text, ".");
        assert!(
            decode_spans(value("Person", 6, "José", 0.4), &labels, "🧪 José", 0, 0.5)
                .unwrap()
                .is_empty()
        );
        let mut invalid_confidence = synthetic_dot;
        invalid_confidence["confidence"] = json!(1.1);
        for invalid in [
            json!({"entities": {"Person": [invalid_confidence]}}),
            value("Place", 6, "José", 0.8),
            value("Person", 8, "José.", 0.8),
            value("Person", 7, "Joey.", 0.8),
            value("Person", 6, "José", 1.1),
        ] {
            assert!(matches!(
                decode_spans(invalid, &labels, "🧪 José", 0, 0.5),
                Err(ExtractorError::OutputDecodeFailed { .. })
            ));
        }
    }

    #[test]
    fn merge_prefers_the_highest_confidence_within_each_label() {
        let make = |label: &str, start, end, confidence| ClassifiedSpan {
            label: label.into(),
            text: "value".into(),
            char_start: start,
            char_end: end,
            confidence,
        };
        let mut spans = vec![
            make("Person", 0, 4, 0.6),
            make("Person", 0, 8, 0.9),
            make("Person", 0, 8, 0.8),
            make("Place", 0, 8, 0.95),
            make("Person", 8, 10, 0.5),
        ];
        merge_spans(&mut spans);
        assert_eq!(
            spans,
            [
                make("Person", 0, 8, 0.9),
                make("Place", 0, 8, 0.95),
                make("Person", 8, 10, 0.5)
            ]
        );
    }

    #[test]
    fn fingerprints_every_artifact_and_names_missing_or_invalid_files() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        fs::write(root.join(CONFIG), b"{}").unwrap();
        let result = Artifacts::open(root);
        assert!(
            matches!(result, Err(ExtractorError::ModelNotFound { id }) if id.contains(ENCODER_CONFIG) && id.contains("bootstrap-model.sh --only ner"))
        );
        fs::create_dir(root.join("encoder_config")).unwrap();
        fs::write(root.join(ENCODER_CONFIG), b"{}").unwrap();
        fs::write(root.join(TOKENIZER), b"{}").unwrap();
        fs::write(root.join(WEIGHTS), b"corrupt model").unwrap();
        assert!(
            matches!(Artifacts::open(root), Err(ExtractorError::InferenceFailed { reason }) if reason.contains(WEIGHTS))
        );

        let files = [
            (CONFIG, b"a".as_slice()),
            (ENCODER_CONFIG, b"b"),
            (TOKENIZER, b"c"),
            (WEIGHTS, b"d"),
        ];
        let canceled = AtomicBool::new(false);
        let original = artifact_fingerprint(files, &canceled).unwrap();
        assert_eq!(original.len(), 32);
        for index in 0..files.len() {
            let mut next = files;
            next[index].1 = b"updated";
            assert_ne!(original, artifact_fingerprint(next, &canceled).unwrap());
        }
        canceled.store(true, Ordering::Relaxed);
        assert!(artifact_fingerprint(files, &canceled).is_none());
    }

    #[test]
    fn bundled_identity_accepts_pin_and_rejects_changed_artifact_bytes() {
        let bundled = ClassifierConfig::auto_discover_with(
            &|key| (key == "XDG_DATA_HOME").then(|| "/verified/install".into()),
            &|_| true,
        );
        let path = bundled.model_path();
        let expected = "f7e810605dad8a27f316cfaa1c52d7fa";
        let identity = bundled.expected_model_fingerprint();
        verify_model_identity(path, identity, expected).unwrap();

        let mut files = [
            (CONFIG, b"{}".as_slice()),
            (ENCODER_CONFIG, b"{}"),
            (TOKENIZER, b"{}"),
            (WEIGHTS, b"weights"),
        ];
        let canceled = AtomicBool::new(false);
        let original = artifact_fingerprint(files, &canceled).unwrap();
        files[0].1 = b"{} ";
        let actual = artifact_fingerprint(files, &canceled).unwrap();
        assert_ne!(actual, original);
        assert_eq!(
            verify_model_identity(path, identity, &actual),
            Err(ExtractorError::ModelIdentityMismatch {
                path: path.to_owned(),
                expected,
                actual: actual.clone(),
            })
        );

        let explicit = ClassifierConfig::with_model_path(path.to_owned());
        verify_model_identity(path, explicit.expected_model_fingerprint(), &actual).unwrap();
    }

    #[test]
    fn resolves_overlap_policy_for_inference_at_load() {
        assert_eq!(model_overlap_policy("nested"), Ok(OverlapPolicy::Nested));
        assert_eq!(model_overlap_policy("flat"), Ok(OverlapPolicy::Disallow));
        assert!(matches!(
            model_overlap_policy("unsupported"),
            Err(ExtractorError::InferenceFailed { reason })
                if reason.contains("unknown overlap_policy") && reason.contains("unsupported")
        ));
    }

    #[test]
    #[ignore = "requires BRAIN_NER_MODEL_PATH and an installed GLiNER2.5 boundary model"]
    fn installed_model_batches_exact_unicode_and_empty_rows() {
        let path =
            std::env::var_os("BRAIN_NER_MODEL_PATH").expect("model path required for native smoke");
        let classifier =
            BoundaryClassifier::load(&ClassifierConfig::with_model_path(path.into())).unwrap();
        assert_eq!(classifier.version().len(), 32);
        let text = "🧪 Alice met Bob in Paris.";
        let labels: &[&str] = &["Person", "Place"];
        let rows = classifier
            .predict_batch(&[
                (text, labels),
                ("", labels),
                ("Alice met Bob", &[]),
                (text, labels),
            ])
            .unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0], rows[3]);
        assert!(rows[1].is_empty() && rows[2].is_empty());
        for span in &rows[0] {
            assert_eq!(
                text.get(span.char_start..span.char_end),
                Some(span.text.as_str())
            );
        }
        assert!(rows[0]
            .iter()
            .any(|span| span.label == "Person" && span.text == "Alice"));

        let distraction: Vec<_> = (0..70)
            .map(|index| {
                format!(
                    "Synthetic unrelated annotation class for imaginary objects number {index:02}"
                )
            })
            .collect();
        let mut labels: Vec<_> = distraction.iter().map(String::as_str).collect();
        labels.push("Person");
        let mut prompts = 0;
        visit_label_prompts(
            &labels,
            384,
            None,
            |schema| classifier.encoded_len("", schema),
            |_, _, _| {
                prompts += 1;
                Ok(ClassifyCompletion::Complete)
            },
        )
        .unwrap();
        assert!(prompts > 1);
        labels.push("Place");
        let rows = classifier
            .predict_batch(&[(text, &labels), (text, &labels)])
            .unwrap();
        for row in rows {
            assert!(row
                .iter()
                .any(|span| span.label == "Person" && span.text == "Alice"));
            assert!(row
                .iter()
                .any(|span| span.label == "Place" && span.text == "Paris"));
            eprintln!(
                "{prompts} bounded prompts, {} labels, later Person Alice and Place Paris",
                labels.len()
            );
        }
        let oversized = format!("{} {text}", "x".repeat(3 * MAX_WINDOW_BYTES));
        let rows = classifier
            .predict_batch(&[(&oversized, &labels), (text, &labels)])
            .unwrap();
        for (source, spans) in [oversized.as_str(), text].into_iter().zip(rows) {
            assert!(spans.iter().any(|span| span.label == "Person"
                && span.text == "Alice"
                && source.get(span.char_start..span.char_end) == Some("Alice")));
        }
    }
}
