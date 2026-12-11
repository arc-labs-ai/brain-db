mod checkpoint;
mod manifest;
mod parity;
mod quantize;

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use anyhow::{ensure, Result};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [source, destination, worker] = args.as_slice() else {
        anyhow::bail!(
            "usage: brain-extraction-convert <source.safetensors> <output-dir> <worker-binary>"
        );
    };
    let destination = Path::new(destination);
    let source = Path::new(source);
    let configs = checkpoint::parent_dir(source);
    ensure!(!destination.exists(), "output directory already exists");
    let staging = tempfile::tempdir_in(checkpoint::parent_dir(destination))?;
    quantize::convert_weights(source, staging.path())?;
    checkpoint::copy_configs(configs, staging.path())?;
    manifest::write_checksums(staging.path())?;
    let agreement = parity::verify(source, configs, staging.path(), Path::new(worker))?;
    fs::set_permissions(staging.path(), fs::Permissions::from_mode(0o755))?;
    fs::rename(staging.path(), destination)?;
    println!("W5 span agreement {}/{}", agreement.0, agreement.1);
    Ok(())
}
