use brain_core::{LeadingZeroLanes, VECTOR_DIM};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatementVectorWidth(u16);

impl StatementVectorWidth {
    pub const DEFAULT: Self = Self(256);

    pub fn new(width: u16) -> Result<Self, StatementVectorWidthError> {
        if (64..=VECTOR_DIM as u16).contains(&width) && width.is_multiple_of(8) {
            Ok(Self(width))
        } else {
            Err(StatementVectorWidthError { width })
        }
    }

    pub fn get(self) -> u16 {
        self.0
    }

    /// Whether a resident set of this width can hold a stored vector with
    /// `zeros` leading zero lanes: its resident prefix has a direction to
    /// rank by. A vector refused here is never held by any set of this width.
    pub fn holds(self, zeros: LeadingZeroLanes) -> bool {
        !zeros.covers(self.0)
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error("statement vector width {width} is outside 64..=1024 in steps of 8")]
pub struct StatementVectorWidthError {
    width: u16,
}

pub struct ReducedVector(Vec<f32>);

impl ReducedVector {
    pub fn values(&self) -> &[f32] {
        &self.0
    }

    pub fn into_values(self) -> Vec<f32> {
        self.0
    }
}

/// The unit-norm resident prefix of `full`; `None` when the prefix holds a
/// nonfinite lane or `width` does not hold it (every lane of the prefix is
/// zero).
pub fn reduce(full: &[f32; VECTOR_DIM], width: StatementVectorWidth) -> Option<ReducedVector> {
    let prefix = &full[..usize::from(width.get())];
    let mut squared_norm = 0.0;
    for &value in prefix {
        if !value.is_finite() {
            return None;
        }
        squared_norm += f64::from(value).powi(2);
    }
    if !width.holds(LeadingZeroLanes::of(full)) {
        return None;
    }
    let norm = squared_norm.sqrt();
    Some(ReducedVector(
        prefix
            .iter()
            .map(|&value| (f64::from(value) / norm) as f32)
            .collect(),
    ))
}

#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedVector {
    values: Vec<i8>,
    scale: f32,
}

impl QuantizedVector {
    /// A stored quantized vector; refuses a nonfinite or negative scale.
    pub fn from_parts(values: Vec<i8>, scale: f32) -> Option<Self> {
        (scale.is_finite() && scale >= 0.0).then_some(Self { values, scale })
    }

    pub fn values(&self) -> &[i8] {
        &self.values
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }
}

/// Symmetric INT8 quantisation with a per-vector scale.
/// See the [NVIDIA TensorRT developer guide](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-825/developer-guide/index.html).
pub fn quantize(v: &ReducedVector) -> QuantizedVector {
    let max_abs = v.values().iter().map(|x| x.abs()).fold(0.0, f32::max);
    let scale = max_abs / 127.0;
    let values = if scale == 0.0 {
        vec![0; v.values().len()]
    } else {
        v.values()
            .iter()
            .map(|x| (x / scale).round_ties_even().clamp(-127.0, 127.0) as i8)
            .collect()
    };
    QuantizedVector { values, scale }
}

pub fn score(row: &[i8], row_scale: f32, cue: &QuantizedVector) -> f32 {
    debug_assert_eq!(row.len(), cue.values.len());
    let dot: i32 = row
        .iter()
        .zip(&cue.values)
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum();
    dot as f32 * row_scale * cue.scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_statement_vector_prefix_has_unit_norm() {
        let width = StatementVectorWidth::DEFAULT;
        let mut full = [0.0; VECTOR_DIM];
        full[0] = 0.3;
        full[1] = 0.4;
        full[usize::from(width.get())] = 0.75_f32.sqrt();

        let reduced = reduce(&full, width).expect("nonzero finite prefix");
        let values = reduced.values();
        assert_eq!(values.len(), usize::from(width.get()));
        let norm = values.iter().map(|value| value.powi(2)).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6, "prefix norm: {norm}");
        assert!((values[0] - 0.6).abs() < 1e-6);
        assert!((values[1] - 0.8).abs() < 1e-6);
    }
}
