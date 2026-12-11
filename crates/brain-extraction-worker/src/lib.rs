#[path = "weights/gguf.rs"]
mod gguf;

use std::path::Path;

use anyhow::Result;
use candle_core::{DType, Device};
use gliner_rs::model::BoundaryModel;

use gguf::QuantizedWeights;

pub const DENSE_WEIGHTS: &str = "model.safetensors";
pub const QUANTIZED_WEIGHTS: &str = "encoder.gguf";

pub fn load_q8_model(config_dir: &Path, weights_dir: &Path) -> Result<BoundaryModel> {
    let encoder = QuantizedWeights::load(&weights_dir.join(QUANTIZED_WEIGHTS))?;
    BoundaryModel::load_checkpoint(
        config_dir,
        &weights_dir.join(DENSE_WEIGHTS),
        &Device::Cpu,
        DType::F16,
        Some(&|name| encoder.tensor(name)),
    )
}
