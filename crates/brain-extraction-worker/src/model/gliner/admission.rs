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

    #[test]
    fn extraction_admission_refuses_only_oversized_item() {
        let shape = EncoderShape {
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
        };
        let memory_ids = [[1; 16], [2; 16], [3; 16]];
        let mut output = Predictions::new(memory_ids.into_iter());
        let windows = [
            Window::new(0, 0, 8, "Ada"),
            Window::new(1, 0, 8, "short first window"),
            Window::new(1, 10, 384, "oversized second window"),
            Window::new(2, 0, 8, "Bob"),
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
        assert_eq!(admitted, [0, 2]);
        let result = serde_json::to_value(output.finish()).unwrap();
        assert!(result[0]["spans"].is_array());
        assert_eq!(result[1]["err"]["code"], "memory_limit");
        assert_eq!(result[1]["err"]["retryable"], true);
        assert!(result[2]["spans"].is_array());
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
