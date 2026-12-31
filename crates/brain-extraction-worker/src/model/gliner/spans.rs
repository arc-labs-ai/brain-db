use std::collections::btree_map::Entry;
use std::collections::BTreeMap;

use serde::Deserialize;

use super::inference_failure;
use crate::protocol::{Failure, GroupOutput, Input, Output, Span, MAX_FRAME};

const MAX_MEMORY_SPANS: usize = 4096;
const SPAN_FRAME_BYTES: usize = 48;

pub struct Window<'a> {
    row: usize,
    prompt: usize,
    offset: usize,
    tokens: usize,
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

impl<'a> Window<'a> {
    pub fn new(row: usize, prompt: usize, offset: usize, tokens: usize, text: &'a str) -> Self {
        Self {
            row,
            prompt,
            offset,
            tokens,
            text,
        }
    }

    pub fn row(&self) -> usize {
        self.row
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn prompt(&self) -> usize {
        self.prompt
    }

    pub fn text(&self) -> &'a str {
        self.text
    }

    pub fn decode(
        &self,
        prediction: serde_json::Value,
        labels: &BTreeMap<&str, Vec<u16>>,
        predictions: &mut Predictions,
    ) -> Result<(), Failure> {
        let raw: RawEntities = serde_json::from_value(prediction)
            .map_err(|_| inference_failure("prediction decode"))?;
        let offsets: Vec<_> = self
            .text
            .char_indices()
            .map(|(byte, _)| byte)
            .chain([self.text.len()])
            .collect();
        let chars = offsets.len() - 1;
        for (label, entities) in raw.entities {
            let ids = labels
                .get(label.as_str())
                .ok_or_else(|| inference_failure("prediction label"))?;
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
                for &label_id in ids {
                    predictions.push(
                        self.row,
                        (self.offset + start) as u32,
                        (self.offset + end) as u32,
                        label_id,
                        entity.confidence,
                    )?;
                }
            }
        }
        Ok(())
    }
}

struct MemoryPrediction {
    memory_id: [u8; 16],
    group_count: usize,
    remaining_spans: usize,
}

type SpanKey = (u32, u32, u16);

struct GroupPrediction {
    group_id: u16,
    memory: usize,
    spans: Result<BTreeMap<SpanKey, f32>, Failure>,
}

pub struct Predictions {
    items: Vec<MemoryPrediction>,
    groups: Vec<GroupPrediction>,
    remaining_bytes: usize,
}

impl Predictions {
    pub fn new(items: &[Input]) -> Result<Self, Failure> {
        let group_count = items.iter().map(|item| item.groups.len()).sum::<usize>();
        // A response reserves space for every memory and group, including group errors.
        let envelope_bytes = 64 + 64 * items.len() + 192 * group_count;
        let remaining_bytes = MAX_FRAME
            .checked_sub(envelope_bytes)
            .ok_or_else(|| Failure::bad_request("prediction groups exceed the frame limit"))?;
        let mut predictions = Self {
            items: Vec::with_capacity(items.len()),
            groups: Vec::with_capacity(group_count),
            remaining_bytes,
        };
        for (memory, item) in items.iter().enumerate() {
            predictions.items.push(MemoryPrediction {
                memory_id: item.memory_id,
                group_count: item.groups.len(),
                remaining_spans: MAX_MEMORY_SPANS,
            });
            predictions
                .groups
                .extend(item.groups.iter().map(|group| GroupPrediction {
                    group_id: group.group_id,
                    memory,
                    spans: Ok(BTreeMap::new()),
                }));
        }
        Ok(predictions)
    }

    pub fn refuse(&mut self, row: usize) {
        self.fail(row, Failure::window_memory_limit());
    }

    pub fn fail(&mut self, row: usize, failure: Failure) {
        let group = &mut self.groups[row];
        if group.spans.is_ok() {
            let spans = std::mem::replace(&mut group.spans, Err(failure)).unwrap();
            self.remaining_bytes += spans.len() * SPAN_FRAME_BYTES;
            self.items[group.memory].remaining_spans += spans.len();
        }
    }

    pub fn is_refused(&self, row: usize) -> bool {
        self.groups[row].spans.is_err()
    }

    pub fn finish(self) -> Vec<Output> {
        let mut groups = self.groups.into_iter().map(GroupPrediction::finish);
        self.items
            .into_iter()
            .map(|item| {
                Output::new(
                    item.memory_id,
                    groups.by_ref().take(item.group_count).collect(),
                )
            })
            .collect()
    }

    fn push(
        &mut self,
        row: usize,
        start: u32,
        end: u32,
        label_id: u16,
        score: f32,
    ) -> Result<(), Failure> {
        let group = &mut self.groups[row];
        let memory = &mut self.items[group.memory];
        let spans = group.spans.as_mut().expect("admitted group");
        match spans.entry((start, end, label_id)) {
            Entry::Occupied(mut entry) => {
                if score.total_cmp(entry.get()).is_gt() {
                    entry.insert(score);
                }
            }
            Entry::Vacant(entry) => {
                if memory.remaining_spans == 0 || self.remaining_bytes < SPAN_FRAME_BYTES {
                    return Err(Failure::bad_request("predictions exceed the result limit"));
                }
                memory.remaining_spans -= 1;
                self.remaining_bytes -= SPAN_FRAME_BYTES;
                entry.insert(score);
            }
        }
        Ok(())
    }
}

impl GroupPrediction {
    fn finish(self) -> GroupOutput {
        GroupOutput::new(
            self.group_id,
            self.spans.map(|spans| {
                spans
                    .into_iter()
                    .map(|((start, end, label_id), score)| Span {
                        start,
                        end,
                        label_id,
                        score,
                    })
                    .collect()
            }),
        )
    }
}
