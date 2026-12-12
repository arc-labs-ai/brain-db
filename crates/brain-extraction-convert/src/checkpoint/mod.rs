use std::fs;
use std::path::Path;

use anyhow::Result;
use candle_core::safetensors::BufferedSafetensors;

pub const DENSE_WEIGHTS: &str = "model.safetensors";
pub const CONFIG_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "encoder_config/config.json",
];

pub fn read_weights(source: &Path) -> Result<BufferedSafetensors> {
    Ok(BufferedSafetensors::new(fs::read(source)?)?)
}

pub fn copy_configs(source: &Path, destination: &Path) -> Result<()> {
    fs::create_dir(destination.join("encoder_config"))?;
    for name in CONFIG_FILES {
        fs::copy(source.join(name), destination.join(name))?;
    }
    Ok(())
}

pub fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}
