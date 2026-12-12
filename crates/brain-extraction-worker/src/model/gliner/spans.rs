use std::collections::BTreeMap;

use serde::Deserialize;

use super::inference_failure;
use crate::protocol::{Failure, Output, Span};

pub struct Window<'a> {
    row: usize,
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
    pub fn new(row: usize, offset: usize, tokens: usize, text: &'a str) -> Self {
        Self {
            row,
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

    pub fn text(&self) -> &'a str {
        self.text
    }

    pub fn decode(
        &self,
        prediction: serde_json::Value,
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

struct Prediction {
    memory_id: [u8; 16],
    spans: Option<Vec<Span>>,
}

pub struct Predictions {
    items: Vec<Prediction>,
    remaining_bytes: usize,
}

impl Predictions {
    pub fn new(ids: impl Iterator<Item = [u8; 16]>) -> Self {
        Self {
            items: ids
                .map(|memory_id| Prediction {
                    memory_id,
                    spans: Some(Vec::new()),
                })
                .collect(),
            remaining_bytes: crate::protocol::MAX_FRAME,
        }
    }

    pub fn refuse(&mut self, row: usize) {
        if let Some(spans) = self.items[row].spans.take() {
            self.remaining_bytes += spans.iter().map(encoded_span_bytes).sum::<usize>();
        }
    }

    pub fn is_refused(&self, row: usize) -> bool {
        self.items[row].spans.is_none()
    }

    pub fn finish(self) -> Vec<Output> {
        self.items
            .into_iter()
            .map(|item| match item.spans {
                Some(mut spans) => {
                    merge_spans(&mut spans);
                    Output::new(item.memory_id, spans)
                }
                None => Output::refused(item.memory_id),
            })
            .collect()
    }

    fn push(&mut self, row: usize, span: Span) -> Result<(), Failure> {
        // Bound retained spans by their label bytes and CBOR field overhead.
        self.remaining_bytes = self
            .remaining_bytes
            .checked_sub(encoded_span_bytes(&span))
            .ok_or_else(|| Failure::bad_request("predictions exceed the frame limit"))?;
        self.items[row]
            .spans
            .as_mut()
            .expect("admitted row")
            .push(span);
        Ok(())
    }
}

fn encoded_span_bytes(span: &Span) -> usize {
    48 + span.label.len()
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
