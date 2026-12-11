mod integrity;

use std::path::Path;

use anyhow::Result;
use brain_extraction_worker::{load_q8_model, DENSE_WEIGHTS, QUANTIZED_WEIGHTS};
use gliner_rs::model::BoundaryModel;

use integrity::verify_files;

pub fn load(dir: &Path, common_files: &[&str]) -> Result<BoundaryModel> {
    verify_files(
        dir,
        common_files
            .iter()
            .copied()
            .chain([DENSE_WEIGHTS, QUANTIZED_WEIGHTS]),
    )?;
    load_q8_model(dir, dir)
}
