use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Read};
use std::ops::Range;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device};
use gliner_rs::{model::BoundaryModel, ExtractOptions, Schema};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::config::Weights;
use crate::gguf::QuantizedWeights;
use crate::ipc::{Failure, Output, Request, Span};
use crate::rss::MemoryBudget;

const MAX_TOKENS: usize = 384;
const MAX_PADDED_PAIRS: usize = 2 * MAX_TOKENS * MAX_TOKENS;
const BATCH_WIDTH: usize = 8;
const MAX_INPUT_BYTES: usize = 64 * 1024;
const MAX_WINDOW_BYTES: usize = 4096;
const OVERLAP_WORDS: usize = 32;
const COMMON_FILES: [&str; 3] = [
    "config.json",
    "encoder_config/config.json",
    "tokenizer.json",
];

use super::ExtractionModel;

pub const NAME: &str = "gliner2.5-multi-v1";

pub struct Model(BoundaryModel);

impl Model {
    pub fn load(dir: &Path, weights: Weights) -> Result<Self> {
        let (dense, gguf) = match weights {
            Weights::Q8 => ("model.safetensors", Some("encoder.gguf")),
            Weights::F16 => ("model-f16.safetensors", None),
        };
        verify_files(dir, COMMON_FILES.into_iter().chain([dense]).chain(gguf))?;
        let quantized = gguf
            .map(|name| QuantizedWeights::load(&dir.join(name)))
            .transpose()?;
        let model = match &quantized {
            Some(weights) => BoundaryModel::load_checkpoint(
                dir,
                &dir.join(dense),
                &Device::Cpu,
                DType::F16,
                Some(&|name| weights.tensor(name)),
            ),
            None => BoundaryModel::load_checkpoint(
                dir,
                &dir.join(dense),
                &Device::Cpu,
                DType::F16,
                None,
            ),
        }?;
        Ok(Self(model))
    }
}

impl ExtractionModel for Model {
    fn extract(&self, request: Request, budget: &MemoryBudget) -> Result<Vec<Output>, Failure> {
        let items = request
            .items
            .iter()
            .map(|item| Output {
                memory_id: item.memory_id,
                spans: Vec::new(),
            })
            .collect();
        let mut output = Predictions {
            items,
            remaining_bytes: crate::ipc::MAX_FRAME,
        };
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
            let width = self.prompt_width(remaining)?;
            let schema = Schema::new().entities(remaining[..width].iter().copied());
            remaining = &remaining[width..];
            let mut windows = Vec::new();
            let mut padded = 0;
            for (row, item) in request.items.iter().enumerate() {
                let text = classifier_prefix(&item.text);
                self.visit_windows(text, &schema, |range, tokens| {
                    let next_padded = padded.max(tokens);
                    if windows.len() == BATCH_WIDTH
                        || (windows.len() + 1) * next_padded * next_padded > MAX_PADDED_PAIRS
                    {
                        self.extract_windows(&windows, &schema, &options, budget, &mut output)?;
                        windows.clear();
                        padded = 0;
                    }
                    padded = padded.max(tokens);
                    windows.push(Window {
                        row,
                        offset: range.start,
                        text: &text[range],
                    });
                    Ok(())
                })?;
            }
            self.extract_windows(&windows, &schema, &options, budget, &mut output)?;
        }
        budget.check()?;
        for item in &mut output.items {
            merge_spans(&mut item.spans);
        }
        Ok(output.items)
    }
}

impl Model {
    fn prompt_width(&self, labels: &[&str]) -> Result<usize, Failure> {
        let mut width = 0;
        for count in 1..=labels.len() {
            let schema = Schema::new().entities(labels[..count].iter().copied());
            if self.encoded_len("", &schema)? > MAX_TOKENS - 32 {
                break;
            }
            width = count;
        }
        if width == 0 {
            return Err(Failure::bad_request("label leaves no room for text"));
        }
        Ok(width)
    }

    fn encoded_len(&self, text: &str, schema: &Schema) -> Result<usize, Failure> {
        self.0
            .processor()
            .prepare(text, schema, None)
            .map(|prepared| prepared.input_ids.len())
            .map_err(|_| inference_failure("tokenization"))
    }

    fn visit_windows(
        &self,
        text: &str,
        schema: &Schema,
        mut visit: impl FnMut(Range<usize>, usize) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        if text.trim().is_empty() {
            return Ok(());
        }
        if text.len() <= MAX_WINDOW_BYTES {
            let tokens = self.encoded_len(text, schema)?;
            if tokens <= MAX_TOKENS {
                return visit(0..text.len(), tokens);
            }
        }
        let words = self.0.word_splitter().split(text, false);
        let mut next = 0;
        while next < words.len() {
            let start = words[next].byte_start;
            let available = &words[next..words.len().min(next + MAX_TOKENS)];
            let mut count =
                available.partition_point(|word| word.byte_end - start <= MAX_WINDOW_BYTES);
            while count > 0 {
                let end = available[count - 1].byte_end;
                let tokens = self.encoded_len(&text[start..end], schema)?;
                if tokens <= MAX_TOKENS {
                    visit(start..end, tokens)?;
                    break;
                }
                count /= 2;
            }
            if count == 0 {
                self.visit_word_pieces(text, start..words[next].byte_end, schema, &mut visit)?;
                next += 1;
            } else if next + count == words.len() {
                break;
            } else {
                next += count - OVERLAP_WORDS.min(count / 2);
            }
        }
        Ok(())
    }

    fn visit_word_pieces(
        &self,
        text: &str,
        word: Range<usize>,
        schema: &Schema,
        visit: &mut impl FnMut(Range<usize>, usize) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let mut start = word.start;
        while start < word.end {
            let scalar_end = text.ceil_char_boundary(start + 1);
            let mut end = text.floor_char_boundary(word.end.min(start + MAX_WINDOW_BYTES));
            loop {
                let tokens = self.encoded_len(&text[start..end], schema)?;
                if tokens <= MAX_TOKENS {
                    visit(start..end, tokens)?;
                    start = end;
                    break;
                }
                if end == scalar_end {
                    return Err(Failure::bad_request("text cannot fit the encoder context"));
                }
                end = text.floor_char_boundary(scalar_end.max(start + (end - start) / 2));
            }
        }
        Ok(())
    }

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
        let texts: Vec<_> = windows.iter().map(|window| window.text).collect();
        let predictions = self
            .0
            .extract_batch(&texts, schema, options)
            .map_err(|_| inference_failure("forward pass"))?;
        budget.check()?;
        for (window, prediction) in windows.iter().zip(predictions) {
            let raw: RawEntities = serde_json::from_value(prediction)
                .map_err(|_| inference_failure("prediction decode"))?;
            window.decode(raw, output)?;
        }
        Ok(())
    }
}

fn merge_spans(spans: &mut Vec<Span>) {
    spans.sort_unstable_by(|a, b| {
        a.label
            .cmp(&b.label)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| (a.start, a.end).cmp(&(b.start, b.end)))
    });
    let mut label = String::new();
    let mut kept = BTreeMap::new();
    spans.retain(|span| {
        if label != span.label {
            label.clone_from(&span.label);
            kept.clear();
        }
        if kept
            .range(..span.end)
            .next_back()
            .is_some_and(|(_, &end)| end > span.start)
        {
            return false;
        }
        kept.insert(span.start, span.end);
        true
    });
    spans.sort_unstable_by(|a, b| (a.start, a.end, &a.label).cmp(&(b.start, b.end, &b.label)));
}

fn inference_failure(phase: &'static str) -> Failure {
    tracing::warn!(phase, "worker inference failed");
    Failure::internal()
}

fn verify_files<'a>(dir: &Path, names: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let manifest = File::open(dir.join("SHA256SUMS")).context("opening model SHA256SUMS")?;
    let mut checksums = String::new();
    manifest.take(16 * 1024).read_to_string(&mut checksums)?;
    for name in names {
        let mut entries = checksums.lines().filter_map(|line| {
            let (hash, file) = line.split_once([' ', '\t'])?;
            (file.trim_start_matches([' ', '\t', '*']) == name).then_some(hash)
        });
        let expected = entries
            .next()
            .with_context(|| format!("missing checksum for {name}"))?;
        ensure!(entries.next().is_none(), "duplicate checksum for {name}");
        let mut file = File::open(dir.join(name)).with_context(|| format!("opening {name}"))?;
        ensure!(file.metadata()?.is_file(), "invalid model file {name}");
        let mut hash = Sha256::new();
        io::copy(&mut file, &mut hash)?;
        ensure!(
            format!("{:x}", hash.finalize()).eq_ignore_ascii_case(expected),
            "checksum mismatch for {name}"
        );
    }
    Ok(())
}

fn classifier_prefix(text: &str) -> &str {
    if text.len() <= MAX_INPUT_BYTES {
        return text;
    }
    let end = text.floor_char_boundary(MAX_INPUT_BYTES);
    let prefix = &text[..end];
    if text[end..].starts_with(char::is_whitespace) {
        prefix
    } else {
        &prefix[..prefix.rfind(char::is_whitespace).unwrap_or(end)]
    }
}

struct Window<'a> {
    row: usize,
    offset: usize,
    text: &'a str,
}

#[derive(Deserialize)]
struct RawEntities {
    entities: BTreeMap<String, Vec<RawSpan>>,
}

#[derive(Deserialize)]
struct RawSpan {
    text: String,
    start: usize,
    end: usize,
    confidence: f32,
}

impl Window<'_> {
    fn decode(&self, raw: RawEntities, predictions: &mut Predictions) -> Result<(), Failure> {
        let offsets: Vec<_> = self
            .text
            .char_indices()
            .map(|(byte, _)| byte)
            .chain([self.text.len()])
            .collect();
        let chars = offsets.len() - 1;
        for (label, entities) in raw.entities {
            for entity in entities {
                let appended = entity.end == chars + 1 && !self.text.ends_with(['.', '!', '?']);
                if appended && entity.start == chars && entity.text == "." {
                    continue;
                }
                let (end, surface) = if appended {
                    (chars, entity.text.strip_suffix('.'))
                } else {
                    (entity.end, Some(entity.text.as_str()))
                };
                let bytes = offsets.get(entity.start).zip(offsets.get(end));
                let Some((&start, &end)) = bytes.filter(|&(start, end)| {
                    start < end && surface.is_some() && self.text.get(*start..*end) == surface
                }) else {
                    return Err(inference_failure("span offsets"));
                };
                if !(0.0..=1.0).contains(&entity.confidence) {
                    return Err(inference_failure("span score"));
                }
                predictions.push(
                    self.row,
                    Span {
                        start: (self.offset + start) as u32,
                        end: (self.offset + end) as u32,
                        label: label.clone(),
                        score: entity.confidence,
                    },
                )?;
            }
        }
        Ok(())
    }
}

struct Predictions {
    items: Vec<Output>,
    remaining_bytes: usize,
}

impl Predictions {
    fn push(&mut self, row: usize, span: Span) -> Result<(), Failure> {
        // Bound retained spans by their label bytes and CBOR field overhead.
        self.remaining_bytes = self
            .remaining_bytes
            .checked_sub(48 + span.label.len())
            .ok_or_else(|| Failure::bad_request("predictions exceed the frame limit"))?;
        self.items[row].spans.push(span);
        Ok(())
    }
}
