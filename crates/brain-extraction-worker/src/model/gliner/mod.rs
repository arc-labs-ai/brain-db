mod admission;
#[cfg(test)]
mod deep_extraction_worker;
mod spans;
mod windows;

use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use gliner_rs::{model::BoundaryModel, ExtractOptions, Schema};
use rayon::prelude::*;
use tracing::Span;

use crate::protocol::{Failure, LabelGroup, Output, Request};
use crate::runtime::MemoryBudget;
use crate::weights;

use admission::{Admission, EncoderShape};

const MAX_BATCH_WINDOWS: usize = 4096;
use spans::{Predictions, Window};
use windows::{classifier_prefix, Planner};
const COMMON_FILES: [&str; 3] = [
    "config.json",
    "encoder_config/config.json",
    "tokenizer.json",
];

use super::{BatchProgress, ExtractionModel};

pub const NAME: &str = "gliner2.5-multi-v1";

pub struct Model {
    encoder: BoundaryModel,
    shape: EncoderShape,
}

impl Model {
    pub fn load(dir: &Path) -> Result<Self> {
        let encoder = weights::load(dir, &COMMON_FILES)?;
        let shape = serde_json::from_reader(std::fs::File::open(dir.join(COMMON_FILES[1]))?)?;
        Ok(Self { encoder, shape })
    }
}

impl ExtractionModel for Model {
    fn extract(
        &self,
        request: Request,
        budget: &MemoryBudget,
        progress: &BatchProgress,
    ) -> Result<Vec<Output>, Failure> {
        let mut output = Predictions::new(&request.items)?;
        let control = BatchControl {
            deadline: request.deadline(),
            progress,
        };
        let available = budget.activation_bytes()?;
        let plan = BatchPlan::new(
            &request,
            &Planner::new(&self.encoder),
            &control,
            &mut output,
        )?;
        let options = ExtractOptions {
            threshold: request.threshold,
            include_spans: true,
            include_confidence: true,
            ..Default::default()
        };
        self.extract_windows(&plan, &options, (budget, available), &mut output, &control)?;
        budget.check()?;
        control.check()?;
        Ok(output.finish())
    }
}

struct BatchControl<'a> {
    deadline: Instant,
    progress: &'a BatchProgress,
}

impl BatchControl<'_> {
    fn check(&self) -> Result<(), Failure> {
        self.progress.check_connected()?;
        Failure::check_deadline(self.deadline)
    }
}

struct Prompt<'a> {
    schema: Schema,
    label_ids: BTreeMap<&'a str, Vec<u16>>,
}

struct BatchPlan<'a> {
    prompts: Vec<Prompt<'a>>,
    windows: Vec<Window<'a>>,
    remaining_windows: usize,
}

impl<'a> BatchPlan<'a> {
    fn new(
        request: &'a Request,
        planner: &Planner<'_>,
        control: &BatchControl<'_>,
        output: &mut Predictions,
    ) -> Result<Self, Failure> {
        let mut plan = Self {
            prompts: Vec::new(),
            windows: Vec::new(),
            remaining_windows: MAX_BATCH_WINDOWS,
        };
        let mut row = 0;
        for item in &request.items {
            for group in &item.groups {
                control.check()?;
                let prompt_start = plan.prompts.len();
                let window_start = plan.windows.len();
                if let Err(error) = plan.add_group(row, &item.text, group, planner, control) {
                    plan.windows.truncate(window_start);
                    plan.prompts.truncate(prompt_start);
                    output.fail(row, error);
                }
                row += 1;
            }
        }
        control.check()?;
        Ok(plan)
    }

    fn add_group(
        &mut self,
        row: usize,
        text: &'a str,
        group: &'a LabelGroup,
        planner: &Planner<'_>,
        control: &BatchControl<'_>,
    ) -> Result<(), Failure> {
        group.validate_prompts()?;
        if classifier_prefix(text).len() != text.len() {
            return Err(Failure::bad_request(
                "utterance exceeds the classifier input limit",
            ));
        }
        let mut prompts = Vec::with_capacity(group.labels.len());
        let mut ids: BTreeMap<&str, Vec<u16>> = BTreeMap::new();
        for label in &group.labels {
            let prompt = label.prompt.as_str();
            match ids.entry(prompt) {
                Entry::Occupied(mut entry) => entry.get_mut().push(label.label_id),
                Entry::Vacant(entry) => {
                    prompts.push(prompt);
                    entry.insert(vec![label.label_id]);
                }
            }
        }
        let mut remaining = prompts.as_slice();
        while !remaining.is_empty() {
            control.check()?;
            let width = planner.prompt_width(remaining)?;
            let (labels, rest) = remaining.split_at(width);
            let schema = Schema::new().entities(labels.iter().copied());
            let prompt = self.prompts.len();
            planner.visit_windows(text, &schema, |range, tokens| {
                control.check()?;
                self.remaining_windows =
                    self.remaining_windows.checked_sub(1).ok_or_else(|| {
                        Failure::bad_request("group windows exceed the batch window limit")
                    })?;
                self.windows
                    .push(Window::new(row, prompt, range.start, tokens, &text[range]));
                Ok(())
            })?;
            self.prompts.push(Prompt {
                schema,
                label_ids: labels
                    .iter()
                    .map(|&label| (label, ids.remove(label).unwrap()))
                    .collect(),
            });
            remaining = rest;
        }
        Ok(())
    }
}

impl Model {
    fn extract_windows(
        &self,
        plan: &BatchPlan<'_>,
        options: &ExtractOptions,
        (budget, available): (&MemoryBudget, u64),
        output: &mut Predictions,
        control: &BatchControl<'_>,
    ) -> Result<(), Failure> {
        let span = Span::current();
        let queued_at = Instant::now();
        let mut pending = plan.windows.as_slice();
        while !pending.is_empty() {
            control.check()?;
            let mut admission = Admission::new(available, rayon::current_num_threads());
            let wave = admission.fill(&mut pending, &self.shape, output, budget.metrics());
            if wave.is_empty() {
                continue;
            }
            budget.check()?;
            tracing::debug!(
                windows = wave.len(),
                activation_bytes = admission.reserved_bytes(),
                "extraction worker admitted windows",
            );
            let flight = budget
                .metrics()
                .map(|metrics| metrics.start(wave.len(), queued_at.elapsed()));
            let predictions = wave
                .par_iter()
                .map(|window| {
                    let prompt = &plan.prompts[window.prompt()];
                    let result = span.in_scope(|| {
                        self.encoder
                            .extract_batch(&[window.text()], &prompt.schema, options)
                    });
                    if result.is_ok() {
                        control.progress.window_completed();
                    }
                    result
                })
                .collect::<Vec<_>>();
            drop(flight);
            control.check()?;
            for (window, prediction) in wave.into_iter().zip(predictions) {
                if output.is_refused(window.row()) {
                    continue;
                }
                let decoded = prediction
                    .map_err(|_| inference_failure("forward pass"))
                    .and_then(|mut batch| {
                        batch
                            .pop()
                            .ok_or_else(|| inference_failure("missing prediction"))
                    })
                    .and_then(|prediction| {
                        window.decode(prediction, &plan.prompts[window.prompt()].label_ids, output)
                    });
                if let Err(error) = decoded {
                    output.fail(window.row(), error);
                }
            }
            budget.check_after_wave()?;
        }
        Ok(())
    }
}

fn inference_failure(phase: &'static str) -> Failure {
    tracing::warn!(phase, "worker inference failed");
    Failure::internal()
}
