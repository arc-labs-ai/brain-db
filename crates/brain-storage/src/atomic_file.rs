use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

/// Publish bytes using a temporary sibling. The caller serializes writes to
/// this destination and owns the temporary name.
pub fn write_atomic_file(target: &Path, temporary_name: &str, bytes: &[u8]) -> io::Result<()> {
    let temporary = target.with_file_name(temporary_name);
    let mut file = File::create(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(temporary, target)?;
    File::open(
        target
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?
    .sync_all()
}
