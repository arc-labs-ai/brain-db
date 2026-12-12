mod admission;
mod spans;
mod windows;

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::Result;
use gliner_rs::{model::BoundaryModel, ExtractOptions, Schema};
use rayon::prelude::*;
use tracing::Span;

use crate::protocol::{Failure, Output, Request};
use crate::runtime::MemoryBudget;
use crate::weights;

use admission::{Admission, EncoderShape};

const WINDOW_BUFFER: usize = 32;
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
        let mut output = Predictions::new(request.items.iter().map(|item| item.memory_id));
        let planner = Planner::new(&self.encoder);
        let available = budget.activation_bytes()?;
        let mut unique = BTreeSet::new();
        let labels: Vec<_> = request
            .labels
            .iter()
            .map(String::as_str)
            .filter(|label| unique.insert(*label))
            .collect();
        let options = ExtractOptions {
            threshold: request.threshold,
            include_spans: true,
            include_confidence: true,
            ..Default::default()
        };
        let mut remaining = labels.as_slice();
        while !remaining.is_empty() {
            let width = planner.prompt_width(remaining)?;
            let schema = Schema::new().entities(remaining[..width].iter().copied());
            remaining = &remaining[width..];
            let mut windows = Vec::with_capacity(WINDOW_BUFFER);
            let mut extract = |batch: &[Window<'_>]| {
                self.extract_windows(
                    batch,
                    &schema,
                    &options,
                    (budget, available),
                    &mut output,
                    progress,
                )
            };
            for (row, item) in request.items.iter().enumerate() {
                progress.check_connected()?;
                let text = classifier_prefix(&item.text);
                planner.visit_windows(text, &schema, |range, tokens| {
                    windows.push(Window::new(row, range.start, tokens, &text[range]));
                    if windows.len() == WINDOW_BUFFER {
                        extract(&windows)?;
                        windows.clear();
                    }
                    Ok(())
                })?;
            }
            extract(&windows)?;
        }
        budget.check()?;
        Ok(output.finish())
    }
}

impl Model {
    fn extract_windows(
        &self,
        windows: &[Window<'_>],
        schema: &Schema,
        options: &ExtractOptions,
        (budget, available): (&MemoryBudget, u64),
        output: &mut Predictions,
        progress: &BatchProgress,
    ) -> Result<(), Failure> {
        let span = Span::current();
        let queued_at = std::time::Instant::now();
        let mut pending = windows;
        while !pending.is_empty() {
            progress.check_connected()?;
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
                    let result = span.in_scope(|| {
                        self.encoder
                            .extract_batch(&[window.text()], schema, options)
                    });
                    if result.is_ok() {
                        progress.window_completed();
                    }
                    result
                })
                .collect::<Result<Vec<_>, _>>();
            drop(flight);
            let predictions = predictions.map_err(|_| inference_failure("forward pass"))?;
            for (window, mut batch) in wave.into_iter().zip(predictions) {
                let prediction = batch
                    .pop()
                    .ok_or_else(|| inference_failure("missing prediction"))?;
                window.decode(prediction, output)?;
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
