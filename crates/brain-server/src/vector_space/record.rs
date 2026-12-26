//! The vector space a data directory's vectors live in, as it is stored.
//!
//! One file, written by the first probe that measured the operator's
//! endpoint and read by every later boot:
//!
//! - the provider entry, model and width the space was declared for;
//! - the space's name ([`VectorSpaceIdentity`]), which the arena's sixteen
//!   bytes are derived from and which is read back verbatim;
//! - the reference rows the endpoint answered to the frozen probe inputs,
//!   which every later probe is compared against by cosine.
//!
//! The file is TOML an operator can read, ending in a BLAKE3 checksum line
//! over everything before it. It is written to a temporary file, synced,
//! renamed over the record and the directory synced, so a crash leaves either
//! the previous record or the new one. A record that fails its checksum or
//! does not decode is refused with [`RecordError::Corrupt`] and never
//! replaced: the deployment's vectors are bound to it.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use brain_llm::{VectorSpaceIdentity, VectorSpaceReference};
use serde::{Deserialize, Serialize};

/// File under the data directory holding the record.
pub const RECORD_FILE: &str = "vector_space.toml";

/// Prefix of the record's last line, followed by 64 hex digits.
const CHECKSUM_PREFIX: &str = "# checksum blake3:";

/// Bytes one lane of a recorded row occupies.
const BYTES_PER_LANE: usize = 4;

/// Why the record could not be read or written.
#[derive(Debug, thiserror::Error)]
pub enum RecordError {
    /// The file exists and could not be read.
    #[error("the vector space record at {} could not be read: {detail}", path.display())]
    Unreadable { path: PathBuf, detail: String },
    /// The file was read and is not a whole, valid record.
    #[error(
        "the vector space record at {} is corrupt: {detail}. This deployment's vectors are \
         bound to the space it records, so it is refused rather than replaced; restore it \
         from a backup, or start from a fresh data directory and re-embed",
        path.display()
    )]
    Corrupt { path: PathBuf, detail: String },
    /// The record could not be made durable.
    #[error("the vector space record at {} could not be written: {detail}", path.display())]
    Unwritable { path: PathBuf, detail: String },
}

/// The vector space a deployment's vectors live in.
#[derive(Clone, Debug)]
pub struct VectorSpaceRecord {
    provider: String,
    model: String,
    dimensions: u32,
    identity: VectorSpaceIdentity,
    reference: VectorSpaceReference,
}

/// The record's TOML body.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Stored {
    provider: String,
    model: String,
    dimensions: u32,
    identity: String,
    lanes: usize,
    rows: Vec<String>,
}

impl VectorSpaceRecord {
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        dimensions: u32,
        identity: VectorSpaceIdentity,
        reference: VectorSpaceReference,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            dimensions,
            identity,
            reference,
        }
    }

    /// The provider entry the space was first measured through.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// The model the space was declared for.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The width the space was declared at.
    #[must_use]
    pub fn dimensions(&self) -> u32 {
        self.dimensions
    }

    /// The space's name, which the arena's fingerprint hashes.
    #[must_use]
    pub fn identity(&self) -> &VectorSpaceIdentity {
        &self.identity
    }

    /// The rows every later probe is compared against.
    #[must_use]
    pub fn reference(&self) -> &VectorSpaceReference {
        &self.reference
    }

    /// The record in `data_dir`, or `None` when no probe has written one.
    ///
    /// # Errors
    /// [`RecordError::Unreadable`] when the file cannot be read;
    /// [`RecordError::Corrupt`] when it is torn, fails its checksum or does
    /// not decode.
    pub fn read(data_dir: &Path) -> Result<Option<Self>, RecordError> {
        let path = data_dir.join(RECORD_FILE);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(RecordError::Unreadable {
                    path,
                    detail: e.to_string(),
                })
            }
        };
        let corrupt = |detail: String| RecordError::Corrupt {
            path: path.clone(),
            detail,
        };
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| corrupt(format!("the file is not UTF-8: {e}")))?;
        let body = verified_body(text).map_err(corrupt)?;
        let stored: Stored =
            toml::from_str(body).map_err(|e| corrupt(format!("the body does not decode: {e}")))?;
        let identity = VectorSpaceIdentity::recorded(&stored.identity).ok_or_else(|| {
            corrupt(format!(
                "`{}` is not a recorded space name",
                stored.identity
            ))
        })?;
        let mut rows = Vec::with_capacity(stored.rows.len());
        for (i, encoded) in stored.rows.iter().enumerate() {
            let raw = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|e| corrupt(format!("row {i} is not base64: {e}")))?;
            if raw.len() != stored.lanes * BYTES_PER_LANE {
                return Err(corrupt(format!(
                    "row {i} holds {} bytes for {} lanes of four",
                    raw.len(),
                    stored.lanes
                )));
            }
            rows.push(
                raw.as_chunks::<BYTES_PER_LANE>()
                    .0
                    .iter()
                    .map(|lane| f32::from_le_bytes(*lane))
                    .collect::<Vec<f32>>(),
            );
        }
        let reference = VectorSpaceReference::measure(&rows)
            .map_err(|e| corrupt(format!("the rows are not a space: {e}")))?;
        Ok(Some(Self {
            provider: stored.provider,
            model: stored.model,
            dimensions: stored.dimensions,
            identity,
            reference,
        }))
    }

    /// Make this record the one in `data_dir`, durably.
    ///
    /// # Errors
    /// [`RecordError::Unwritable`] naming the step that failed; the previous
    /// record, if any, is left in place.
    pub fn write(&self, data_dir: &Path) -> Result<(), RecordError> {
        let path = data_dir.join(RECORD_FILE);
        let unwritable = |detail: String| RecordError::Unwritable {
            path: path.clone(),
            detail,
        };
        let stored = Stored {
            provider: self.provider.clone(),
            model: self.model.clone(),
            dimensions: self.dimensions,
            identity: self.identity.as_str().to_owned(),
            lanes: self.reference.lanes(),
            rows: self
                .reference
                .rows()
                .iter()
                .map(|row| {
                    let mut raw = Vec::with_capacity(row.len() * BYTES_PER_LANE);
                    for lane in row {
                        raw.extend_from_slice(&lane.to_le_bytes());
                    }
                    base64::engine::general_purpose::STANDARD.encode(raw)
                })
                .collect(),
        };
        let body = toml::to_string_pretty(&stored).map_err(|e| unwritable(e.to_string()))?;
        let checksum = blake3::hash(body.as_bytes()).to_hex();
        let temp = data_dir.join(format!("{RECORD_FILE}.new"));
        let mut file = std::fs::File::create(&temp)
            .map_err(|e| unwritable(format!("create {}: {e}", temp.display())))?;
        file.write_all(body.as_bytes())
            .and_then(|()| writeln!(file, "{CHECKSUM_PREFIX}{checksum}"))
            .map_err(|e| unwritable(format!("write {}: {e}", temp.display())))?;
        file.sync_all()
            .map_err(|e| unwritable(format!("fsync {}: {e}", temp.display())))?;
        drop(file);
        std::fs::rename(&temp, &path).map_err(|e| unwritable(format!("rename: {e}")))?;
        std::fs::File::open(data_dir)
            .and_then(|dir| dir.sync_all())
            .map_err(|e| unwritable(format!("fsync {}: {e}", data_dir.display())))
    }
}

/// The body of `text`, once its last line proves it whole.
fn verified_body(text: &str) -> Result<&str, String> {
    let trimmed = text
        .strip_suffix('\n')
        .ok_or_else(|| "the file does not end in its checksum line".to_owned())?;
    let (body, last) = match trimmed.rfind('\n') {
        Some(at) => (&text[..=at], &trimmed[at + 1..]),
        None => ("", trimmed),
    };
    let recorded = last
        .strip_prefix(CHECKSUM_PREFIX)
        .ok_or_else(|| "the file does not end in its checksum line".to_owned())?;
    let computed = blake3::hash(body.as_bytes()).to_hex();
    if recorded != computed.as_str() {
        return Err(format!(
            "the checksum line says {recorded} and the body hashes to {computed}"
        ));
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(seed: u64) -> VectorSpaceReference {
        let rows: Vec<Vec<f32>> = (0..brain_llm::IDENTITY_PROBE_INPUTS.len())
            .map(|i| {
                (0..8)
                    .map(|lane| ((seed as usize + i * 8 + lane) % 7) as f32 + 1.0)
                    .collect()
            })
            .collect();
        VectorSpaceReference::measure(&rows).expect("a space")
    }

    fn record(seed: u64) -> VectorSpaceRecord {
        VectorSpaceRecord::new(
            "openai",
            "text-embedding-3-small",
            1024,
            VectorSpaceIdentity::declared("text-embedding-3-small", 1024),
            reference(seed),
        )
    }

    #[test]
    fn a_written_record_reads_back_as_the_same_space_under_the_same_name() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let written = record(1);
        written.write(dir.path()).expect("written");
        let read = VectorSpaceRecord::read(dir.path())
            .expect("readable")
            .expect("a record");
        assert_eq!(read.identity(), written.identity());
        assert_eq!(read.provider(), "openai");
        assert_eq!(read.model(), "text-embedding-3-small");
        assert_eq!(read.dimensions(), 1024);
        assert!(read.reference().compare(written.reference()).is_same());
        assert!(
            !dir.path().join(format!("{RECORD_FILE}.new")).exists(),
            "the temporary file is renamed away"
        );
    }

    #[test]
    fn a_directory_with_no_record_reads_as_none() {
        let dir = tempfile::tempdir().expect("a temp dir");
        assert!(VectorSpaceRecord::read(dir.path())
            .expect("readable")
            .is_none());
    }

    /// A crash part way through a write that bypassed the rename leaves a
    /// prefix of the file: every prefix is refused as corrupt, never read as
    /// a smaller record or as no record.
    #[test]
    fn a_torn_record_is_a_typed_corruption_error() {
        let dir = tempfile::tempdir().expect("a temp dir");
        record(2).write(dir.path()).expect("written");
        let path = dir.path().join(RECORD_FILE);
        let whole = std::fs::read(&path).expect("the record");
        for cut in [
            1,
            whole.len() / 3,
            whole.len() / 2,
            whole.len() - 2,
            whole.len() - 1,
        ] {
            std::fs::write(&path, &whole[..cut]).expect("tear the record");
            match VectorSpaceRecord::read(dir.path()) {
                Err(RecordError::Corrupt { .. }) => {}
                other => panic!("a record torn at {cut} bytes read as {other:?}"),
            }
        }
        assert!(
            std::fs::read(&path).expect("still there").len() < whole.len(),
            "a corrupt record is never replaced by the read"
        );
    }

    #[test]
    fn an_edited_record_fails_its_checksum() {
        let dir = tempfile::tempdir().expect("a temp dir");
        record(3).write(dir.path()).expect("written");
        let path = dir.path().join(RECORD_FILE);
        let text = std::fs::read_to_string(&path).expect("the record");
        let edited = text.replace("dimensions = 1024", "dimensions = 1023");
        assert_ne!(edited, text, "the test must have edited the body");
        std::fs::write(&path, edited).expect("edit");
        let error = VectorSpaceRecord::read(dir.path()).expect_err("refused");
        assert!(matches!(error, RecordError::Corrupt { .. }), "{error:?}");
        assert!(error.to_string().contains("checksum"), "{error}");
    }

    /// A body that hashes correctly but names no recorded space is refused:
    /// the arena's sixteen bytes are derived from the name.
    #[test]
    fn a_record_whose_name_is_not_a_declared_one_is_corrupt() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let written = record(4);
        written.write(dir.path()).expect("written");
        let path = dir.path().join(RECORD_FILE);
        let text = std::fs::read_to_string(&path).expect("the record");
        let body = verified_body(&text).expect("whole");
        let edited = body.replace(written.identity().as_str(), "declared:whatever");
        let checksum = blake3::hash(edited.as_bytes()).to_hex();
        std::fs::write(&path, format!("{edited}{CHECKSUM_PREFIX}{checksum}\n")).expect("edit");
        let error = VectorSpaceRecord::read(dir.path()).expect_err("refused");
        assert!(matches!(error, RecordError::Corrupt { .. }), "{error:?}");
        assert!(error.to_string().contains("declared:whatever"), "{error}");
    }
}
