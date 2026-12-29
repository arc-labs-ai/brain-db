//! Generate a candidate native conformance corpus into an explicit directory.
//!
//! ```text
//! cargo run --locked -p brain-protocol --example write_conformance_corpus -- <output-directory>
//! ```
//!
//! The output directory is the one argument and has no default; it is created
//! when missing. Every case is written as `<name>.bin` and `<name>.json`, plus
//! `index.json`, each replaced atomically. Nothing is written when any case
//! fails its own round trip or the corpus misses an opcode family. Review the
//! candidate, then copy it over `tests/conformance/corpus/`.

use std::error::Error;
use std::fs;
use std::path::Path;

#[path = "../tests/conformance.rs"]
mod conformance;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [path] = args.as_slice() else {
        return Err("usage: write_conformance_corpus <output-directory>".into());
    };
    let path = Path::new(path);
    fs::create_dir_all(path)?;
    let dir = path.canonicalize()?;
    let cases = conformance::write_conformance_corpus(&dir)?;
    println!("wrote {cases} fixtures to {}", dir.display());
    Ok(())
}
