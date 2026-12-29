mod gguf;
mod integrity;

use std::path::Path;

use anyhow::Result;
use candle_core::{DType, Device};
use gliner_rs::model::BoundaryModel;

use gguf::QuantizedWeights;
use integrity::verify_files;

const DENSE_WEIGHTS: &str = "model.safetensors";
const QUANTIZED_WEIGHTS: &str = "encoder.gguf";

pub fn load(dir: &Path, common_files: &[&str]) -> Result<BoundaryModel> {
    verify_files(
        dir,
        common_files
            .iter()
            .copied()
            .chain([DENSE_WEIGHTS, QUANTIZED_WEIGHTS]),
    )?;
    let encoder = QuantizedWeights::load(&dir.join(QUANTIZED_WEIGHTS))?;
    BoundaryModel::load_checkpoint(
        dir,
        &dir.join(DENSE_WEIGHTS),
        &Device::Cpu,
        DType::F16,
        Some(&|name| encoder.tensor(name)),
    )
}
