mod parity;

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;

use anyhow::{ensure, Result};
use brain_extraction_worker::{DENSE_WEIGHTS, QUANTIZED_WEIGHTS};
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::Device;

const PROJECTIONS: &[&str] = &[
    "attention.self.query_proj",
    "attention.self.key_proj",
    "attention.self.value_proj",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
];

fn convert_weights(source: &Path, destination: &Path) -> Result<()> {
    let weights = candle_core::safetensors::BufferedSafetensors::new(fs::read(source)?)?;
    let mut dense = HashMap::new();
    let mut quantized = Vec::new();
    for (name, view) in weights.tensors() {
        let selected = name == "encoder.embeddings.word_embeddings.weight"
            || name
                .strip_prefix("encoder.encoder.layer.")
                .and_then(|path| path.split_once('.'))
                .and_then(|(_, path)| path.strip_suffix(".weight"))
                .is_some_and(|projection| PROJECTIONS.contains(&projection));
        let tensor = candle_core::Tensor::from_raw_buffer(
            view.data(),
            view.dtype().try_into()?,
            view.shape(),
            &Device::Cpu,
        )?;
        if selected {
            quantized.push((name, QTensor::quantize(&tensor, GgmlDType::Q8_0)?));
        } else {
            dense.insert(name, tensor);
        }
    }
    if quantized.len() != 73 {
        anyhow::bail!("expected 73 quantized tensors, found {}", quantized.len());
    }
    quantized.sort_by(|a, b| a.0.cmp(&b.0));
    let references: Vec<_> = quantized
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect();
    let mut file = File::create(destination.join(QUANTIZED_WEIGHTS))?;
    gguf_file::write(&mut file, &[], &references)?;
    candle_core::safetensors::save(&dense, destination.join(DENSE_WEIGHTS))?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [source, destination] = args.as_slice() else {
        anyhow::bail!("usage: brain-extraction-convert <source.safetensors> <output-dir>");
    };
    let destination = Path::new(destination);
    let source = Path::new(source);
    let configs = parent_dir(source);
    ensure!(!destination.exists(), "output directory already exists");
    let staging = tempfile::tempdir_in(parent_dir(destination))?;
    convert_weights(source, staging.path())?;
    parity::verify(source, configs, staging.path())?;
    fs::rename(staging.path(), destination)?;
    Ok(())
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}
