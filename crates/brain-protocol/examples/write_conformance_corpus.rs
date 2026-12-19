//! Generate the native conformance corpus in work-tree scratch space.

use std::error::Error;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};

#[path = "../tests/conformance.rs"]
mod conformance;

fn scratch_output(path: &Path) -> io::Result<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).canonicalize()?;
    let root = manifest.ancestors().nth(3).expect("work-tree root");
    let scratch = root.join(".work/scratchpad");
    if scratch.canonicalize()? != scratch {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "redirected scratch root",
        ));
    }

    let path = std::path::absolute(path)?;
    for ancestor in path.ancestors() {
        let existing = match ancestor.canonicalize() {
            Ok(existing) => existing,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        let suffix = path.strip_prefix(ancestor).expect("output ancestor");
        if existing.starts_with(&scratch)
            && (existing != scratch || !suffix.as_os_str().is_empty())
            && suffix
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
        {
            return Ok(existing.join(suffix));
        }
        break;
    }
    Err(io::Error::new(
        ErrorKind::InvalidInput,
        format!("output directory must be under {}", scratch.display()),
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [path] = args.as_slice() else {
        return Err("usage: write_conformance_corpus <scratch-output-directory>".into());
    };
    let dir = scratch_output(Path::new(path))?;
    fs::create_dir_all(&dir)?;
    let dir = scratch_output(&dir)?;
    let cases = conformance::write_conformance_corpus(&dir)?;
    println!("wrote {cases} fixtures to {}", dir.display());
    Ok(())
}
