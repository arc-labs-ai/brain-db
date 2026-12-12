use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use anyhow::Result;
use sha2::{Digest, Sha256};

use crate::checkpoint::{CONFIG_FILES, DENSE_WEIGHTS};
use crate::quantize::QUANTIZED_WEIGHTS;

pub fn write_checksums(bundle: &Path) -> Result<()> {
    let mut manifest = File::create(bundle.join("SHA256SUMS"))?;
    for name in CONFIG_FILES
        .iter()
        .copied()
        .chain([DENSE_WEIGHTS, QUANTIZED_WEIGHTS])
    {
        let mut hash = Sha256::new();
        io::copy(&mut File::open(bundle.join(name))?, &mut hash)?;
        writeln!(manifest, "{:x}  {name}", hash.finalize())?;
    }
    Ok(())
}
