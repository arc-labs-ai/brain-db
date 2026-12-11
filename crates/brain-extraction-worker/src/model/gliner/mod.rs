mod buckets;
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

use buckets::{visit_buckets, BATCH_WIDTH, MAX_PADDED_PAIRS, SORT_WINDOW};
use spans::{Predictions, Window};
use windows::{classifier_prefix, Planner};
const COMMON_FILES: [&str; 3] = [
    "config.json",
    "encoder_config/config.json",
    "tokenizer.json",
];

use super::ExtractionModel;

pub const NAME: &str = "gliner2.5-multi-v1";

pub struct Model(BoundaryModel);

impl Model {
    pub fn load(dir: &Path) -> Result<Self> {
        Ok(Self(weights::load(dir, &COMMON_FILES)?))
    }
}

impl ExtractionModel for Model {
    fn extract(&self, request: Request, budget: &MemoryBudget) -> Result<Vec<Output>, Failure> {
        let mut output = Predictions::new(request.items.iter().map(|item| item.memory_id));
        let planner = Planner::new(&self.0);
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
            let bucketed = request.items.len() > BATCH_WIDTH;
            let mut windows = Vec::new();
            let mut padded = 0;
            let mut extract = |batch: &[Window<'_>]| {
                self.extract_windows(batch, &schema, &options, budget, &mut output)
            };
            for (row, item) in request.items.iter().enumerate() {
                let text = classifier_prefix(&item.text);
                planner.visit_windows(text, &schema, |range, tokens| {
                    if !bucketed {
                        let next_padded = padded.max(tokens);
                        if windows.len() == BATCH_WIDTH
                            || (windows.len() + 1) * next_padded * next_padded > MAX_PADDED_PAIRS
                        {
                            extract(&windows)?;
                            windows.clear();
                            padded = 0;
                        }
                        padded = padded.max(tokens);
                    }
                    windows.push(Window::new(row, range.start, tokens, &text[range]));
                    if bucketed && windows.len() == SORT_WINDOW {
                        visit_buckets(&mut windows, &mut extract)?;
                        windows.clear();
                    }
                    Ok(())
                })?;
            }
            if bucketed {
                visit_buckets(&mut windows, &mut extract)?;
            } else {
                extract(&windows)?;
            }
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
        budget: &MemoryBudget,
        output: &mut Predictions,
    ) -> Result<(), Failure> {
        if windows.is_empty() {
            return Ok(());
        }
        budget.check()?;
        let texts: Vec<_> = windows.iter().map(Window::text).collect();
        let predictions = if texts.len() > 1 && rayon::current_num_threads() > 1 {
            let span = Span::current();
            texts
                .par_chunks(1)
                .map(|text| span.in_scope(|| self.0.extract_batch(text, schema, options)))
                .collect::<Result<Vec<_>, _>>()
                .map(|batches| batches.into_iter().flatten().collect())
        } else {
            self.0.extract_batch(&texts, schema, options)
        }
        .map_err(|_| inference_failure("forward pass"))?;
        budget.check()?;
        for (window, prediction) in windows.iter().zip(predictions) {
            window.decode(prediction, output)?;
        }
        Ok(())
    }
}

fn inference_failure(phase: &'static str) -> Failure {
    tracing::warn!(phase, "worker inference failed");
    Failure::internal()
}
