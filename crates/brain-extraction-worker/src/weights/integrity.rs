use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

pub fn verify_files<'a>(dir: &Path, names: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let manifest = File::open(dir.join("SHA256SUMS")).context("opening model SHA256SUMS")?;
    let mut checksums = String::new();
    manifest.take(16 * 1024).read_to_string(&mut checksums)?;
    for name in names {
        let mut entries = checksums.lines().filter_map(|line| {
            let (hash, file) = line.split_once([' ', '\t'])?;
            (file.trim_start_matches([' ', '\t', '*']) == name).then_some(hash)
        });
        let expected = entries
            .next()
            .with_context(|| format!("missing checksum for {name}"))?;
        ensure!(entries.next().is_none(), "duplicate checksum for {name}");
        let mut file = File::open(dir.join(name)).with_context(|| format!("opening {name}"))?;
        ensure!(file.metadata()?.is_file(), "invalid model file {name}");
        let mut hash = Sha256::new();
        io::copy(&mut file, &mut hash)?;
        ensure!(
            format!("{:x}", hash.finalize()).eq_ignore_ascii_case(expected),
            "checksum mismatch for {name}"
        );
    }
    Ok(())
}
