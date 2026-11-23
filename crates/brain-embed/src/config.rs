//! Configuration for the embedding layer.
//!
//! `model_path` is the operator-control surface. CPU and FP32 are the
//! only accepted device and dtype; anything else is refused at load.

use std::path::PathBuf;

use candle_core::{DType, Device};

/// Knobs for [`crate::ModelHandle`].
///
/// `device` and `dtype` accept only `Device::Cpu` and `DType::F32`.
/// Other values fail at load with
/// [`crate::EmbedError::UnsupportedDevice`].
#[derive(Debug, Clone)]
pub struct EmbedderConfig {
    /// Directory containing `config.json`, `tokenizer.json`, and
    /// `model.safetensors`. The operator downloads BGE-small (or an
    /// alternative model) here out-of-band; the substrate does not
    /// auto-download.
    pub model_path: PathBuf,

    /// Inference device. `Device::Cpu` only; `Device::Cuda(_)` is
    /// rejected at load.
    pub device: Device,

    /// Inference dtype. `DType::F32` only; FP16 and INT8 are rejected
    /// at load.
    pub dtype: DType,

    /// Number of warm-up inferences to run after load. Default: 3.
    pub warmup_iters: usize,
}

impl EmbedderConfig {
    /// Default config for the given model directory: CPU, FP32, three
    /// warm-up iterations.
    #[must_use]
    pub fn new(model_path: PathBuf) -> Self {
        Self {
            model_path,
            device: Device::Cpu,
            dtype: DType::F32,
            warmup_iters: 3,
        }
    }
}
