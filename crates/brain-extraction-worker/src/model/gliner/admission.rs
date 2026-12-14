use super::spans::{Predictions, Window};
use crate::runtime::AdmissionMetrics;

#[derive(serde::Deserialize)]
pub struct EncoderShape {
    hidden_size: u64,
    num_hidden_layers: u64,
    num_attention_heads: u64,
}

#[derive(Clone, Copy)]
pub struct WindowCost(u64);

impl EncoderShape {
    pub fn cost(&self, tokens: usize) -> WindowCost {
        let tokens = tokens as u64;
        let hidden = tokens
            .saturating_mul(self.hidden_size)
            .saturating_mul(self.num_hidden_layers)
            .saturating_mul(4);
        let attention = tokens
            .saturating_mul(tokens)
            .saturating_mul(self.num_attention_heads)
            .saturating_mul(16);
        let scratch = self
            .hidden_size
            .saturating_mul(self.num_hidden_layers)
            .saturating_mul(2560);
        WindowCost(scratch.saturating_add(hidden).saturating_add(attention))
    }
}

pub struct Admission {
    capacity: u64,
    remaining: u64,
    width: usize,
    windows: usize,
}

impl Admission {
    pub fn new(capacity: u64, width: usize) -> Self {
        Self {
            capacity,
            remaining: capacity,
            width,
            windows: 0,
        }
    }

    pub fn fill<'w, 'text>(
        &mut self,
        pending: &mut &'w [Window<'text>],
        shape: &EncoderShape,
        output: &mut Predictions,
        metrics: Option<&AdmissionMetrics>,
    ) -> Vec<&'w Window<'text>> {
        let mut wave = Vec::with_capacity(self.width.min(pending.len()));
        while let Some((window, tail)) = pending.split_first() {
            if output.is_refused(window.row()) {
                *pending = tail;
                continue;
            }
            let cost = shape.cost(window.tokens());
            if !self.fits_alone(cost) {
                output.refuse(window.row());
                if let Some(metrics) = metrics {
                    metrics.refused();
                }
                *pending = tail;
                continue;
            }
            if !self.try_add(cost) {
                break;
            }
            wave.push(window);
            *pending = tail;
        }
        // A later window can refuse an item already represented in this wave.
        wave.retain(|window| !output.is_refused(window.row()));
        wave
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.capacity - self.remaining
    }

    fn fits_alone(&self, cost: WindowCost) -> bool {
        cost.0 <= self.capacity
    }

    fn try_add(&mut self, cost: WindowCost) -> bool {
        if self.windows == self.width || cost.0 > self.remaining {
            return false;
        }
        self.remaining -= cost.0;
        self.windows += 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{Input, Label, LabelGroup};

    #[test]
    fn extraction_admission_refuses_only_oversized_item() {
        let shape = EncoderShape {
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
        };
        let group = |id, prompt: &str| LabelGroup {
            group_id: id,
            labels: vec![Label {
                label_id: id,
                prompt: prompt.into(),
            }],
        };
        let items = [
            Input {
                memory_id: [1; 16],
                text: "Ada".into(),
                groups: vec![group(0, "person")],
            },
            Input {
                memory_id: [2; 16],
                text: "short first window with oversized second window".into(),
                groups: vec![group(0, "person"), group(1, "location")],
            },
            Input {
                memory_id: [3; 16],
                text: "Bob".into(),
                groups: vec![group(0, "person")],
            },
        ];
        let mut output = Predictions::new(&items).unwrap();
        let (short, oversized) = items[1].text.split_once(" with ").unwrap();
        let oversized_offset = items[1].text.len() - oversized.len();
        let windows = [
            Window::new(0, 0, 0, 8, &items[0].text),
            Window::new(1, 0, 0, 8, short),
            Window::new(1, 0, oversized_offset, 384, oversized),
            Window::new(2, 1, 0, 8, short),
            Window::new(3, 0, 0, 8, &items[2].text),
        ];
        let mut pending = windows.as_slice();
        let budget = 55 * 1024 * 1024;
        let mut admitted = Vec::new();
        for _ in 0..windows.len() {
            let mut admission = Admission::new(budget, 11);
            admitted.extend(
                admission
                    .fill(&mut pending, &shape, &mut output, None)
                    .into_iter()
                    .map(Window::row),
            );
        }
        assert!(pending.is_empty());
        assert_eq!(admitted, [0, 2, 3]);
        let result = serde_json::to_value(output.finish()).unwrap();
        assert!(result[0]["groups"][0]["spans"].is_array());
        let failed = &result[1]["groups"][0]["err"];
        assert_eq!(failed["code"], "memory_limit");
        assert_eq!(failed["retryable"], true);
        assert!(result[1]["groups"][1]["spans"].is_array());
        assert!(result[2]["groups"][0]["spans"].is_array());
    }

    #[test]
    fn extraction_admission_never_exceeds_budget() {
        let shape = EncoderShape {
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
        };
        let mut seed = 12345_u32;
        for budget in [64 * 1024 * 1024, 2 * 1024 * 1024 * 1024]
            .into_iter()
            .cycle()
            .take(1_000)
        {
            let mut wave = Admission::new(budget, 11);
            let mut bytes = 0;
            let mut width = 0;
            for _ in 0..32 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let cost = shape.cost((seed % 384 + 1) as usize);
                if wave.try_add(cost) {
                    bytes += cost.0;
                    width += 1;
                }
                assert!(bytes <= budget);
                assert!(width <= 11);
            }
        }
    }
}
