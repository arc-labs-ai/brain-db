//! ClassifierModel trait + ClassifiedSpan output type + GlinerClassifier.

use std::sync::Arc;

use candle_core::Device;

use super::config::ClassifierConfig;
use super::gliner::{GlinerConfig, GlinerError, GlinerModel};
use super::WEIGHTS_FILE;
use crate::framework::extractor::ExtractorError;

pub trait ClassifierModel: Send + Sync {
    /// Run NER with the given label set. Labels are the plain (de-prefixed)
    /// entity type names the active schema declared, e.g. `["Person",
    /// "Organization"]`. Returned spans carry the same plain label; the
    /// caller (`ClassifierExtractor::run`) remaps back to the schema qname.
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError>;

    /// Run NER over a batch of `(text, labels)` pairs amortising the
    /// model forward pass across `inputs.len()` rows. The classifier
    /// tier dominates extractor latency (single-input GLiNER inference
    /// is ~4s on CPU); batching the backbone GEMM is the lever that
    /// keeps the worker's drain throughput ahead of the encode arrival
    /// rate.
    ///
    /// The default impl falls back to per-row [`Self::predict`] for any
    /// model that doesn't override; downstream callers can still call
    /// `predict_batch` unconditionally. Real impls (`GlinerClassifier`)
    /// override to run a single batched forward pass.
    fn predict_batch(
        &self,
        inputs: &[(&str, &[&str])],
    ) -> Result<Vec<Vec<ClassifiedSpan>>, ExtractorError> {
        let mut out = Vec::with_capacity(inputs.len());
        for (text, labels) in inputs {
            out.push(self.predict(text, labels)?);
        }
        Ok(out)
    }

    /// The largest label set one `predict` / `predict_batch` call accepts.
    /// A call carrying more labels is refused outright and classifies
    /// nothing in that call, so a caller holding a larger set must narrow it
    /// before dispatch.
    fn max_labels(&self) -> usize {
        GlinerConfig::default().max_labels
    }

    /// Pinned model identifier — BLAKE3 fingerprint hex truncated to
    /// 16 bytes. Bumps when weights change.
    fn version(&self) -> &str;
}

/// Output shape from a zero-shot classifier. `label` is verbatim from
/// the labels passed to [`ClassifierModel::predict`] — i.e. the plain
/// (de-prefixed) entity name. The extractor pipeline remaps it back to
/// the schema qname before downstream projection.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassifiedSpan {
    /// Plain entity-type label (e.g. `"Person"`).
    pub label: String,
    /// Span text sliced from the original input.
    pub text: String,
    /// Inclusive character offset of the span start.
    pub char_start: usize,
    /// Exclusive character offset of the span end.
    pub char_end: usize,
    /// Post-sigmoid confidence in `[0, 1]`.
    pub confidence: f32,
}

/// GLiNER-backed [`ClassifierModel`]. Wraps a loaded
/// [`crate::classifier::gliner::GlinerModel`] plus a fingerprint over the
/// `pytorch_model.bin` blob.
pub struct GlinerClassifier {
    model: Arc<GlinerModel>,
    fingerprint_hex: String,
}

impl std::fmt::Debug for GlinerClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlinerClassifier")
            .field("fingerprint", &self.fingerprint_hex)
            .finish()
    }
}

impl GlinerClassifier {
    /// Load from an operator-provided model directory. Returns
    /// [`ExtractorError::ModelNotFound`] when `model_path` is unset or
    /// the directory is missing; load failures (corrupt weights, bad
    /// tokenizer, missing `[ENT]` token) map to
    /// [`ExtractorError::InferenceFailed`].
    pub fn load(config: &ClassifierConfig) -> Result<Self, ExtractorError> {
        if !matches!(config.device, Device::Cpu) {
            return Err(ExtractorError::InferenceFailed {
                reason: "only Device::Cpu is supported in v1".into(),
            });
        }

        let dir = config
            .model_path
            .as_ref()
            .ok_or_else(|| ExtractorError::ModelNotFound {
                id: "model_path unset".into(),
            })?;
        if !dir.is_dir() {
            return Err(ExtractorError::ModelNotFound {
                id: format!("not a directory: {}", dir.display()),
            });
        }

        let gliner_config = GlinerConfig {
            max_len: config.max_seq_len,
            threshold: config.threshold,
            device: config.device.clone(),
            dtype: config.dtype,
            ..GlinerConfig::default()
        };

        let model = GlinerModel::load(dir, gliner_config).map_err(map_gliner_load_err)?;
        let fingerprint_hex = fingerprint_weights(&dir.join(WEIGHTS_FILE))?;

        tracing::info!(
            target: "brain_extractors::classifier",
            model_dir = %dir.display(),
            fingerprint = %fingerprint_hex,
            "loaded gliner classifier",
        );

        Ok(Self {
            model: Arc::new(model),
            fingerprint_hex,
        })
    }
}

impl ClassifierModel for GlinerClassifier {
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        let spans = self.model.predict(text, labels).map_err(|e| match e {
            GlinerError::TooManyLabels { .. } | GlinerError::InputTooLong { .. } => {
                ExtractorError::InferenceFailed {
                    reason: e.to_string(),
                }
            }
            other => ExtractorError::InferenceFailed {
                reason: format!("gliner predict: {other}"),
            },
        })?;
        Ok(spans
            .into_iter()
            .map(|s| ClassifiedSpan {
                label: s.label,
                text: s.text,
                char_start: s.char_start,
                char_end: s.char_end,
                confidence: s.score,
            })
            .collect())
    }

    fn predict_batch(
        &self,
        inputs: &[(&str, &[&str])],
    ) -> Result<Vec<Vec<ClassifiedSpan>>, ExtractorError> {
        let raw = self.model.predict_batch(inputs).map_err(|e| match e {
            GlinerError::TooManyLabels { .. } | GlinerError::InputTooLong { .. } => {
                ExtractorError::InferenceFailed {
                    reason: e.to_string(),
                }
            }
            other => ExtractorError::InferenceFailed {
                reason: format!("gliner predict_batch: {other}"),
            },
        })?;
        Ok(raw
            .into_iter()
            .map(|spans| {
                spans
                    .into_iter()
                    .map(|s| ClassifiedSpan {
                        label: s.label,
                        text: s.text,
                        char_start: s.char_start,
                        char_end: s.char_end,
                        confidence: s.score,
                    })
                    .collect()
            })
            .collect())
    }

    fn max_labels(&self) -> usize {
        self.model.config().max_labels
    }

    fn version(&self) -> &str {
        &self.fingerprint_hex
    }
}

fn map_gliner_load_err(e: GlinerError) -> ExtractorError {
    match e {
        GlinerError::MissingFile(p) => ExtractorError::ModelNotFound { id: p },
        other => ExtractorError::InferenceFailed {
            reason: other.to_string(),
        },
    }
}

/// BLAKE3 fingerprint of the weights file truncated to 16 bytes,
/// rendered as hex. Bumps the `ClassifierModel::version` value
/// whenever the operator swaps in fresh weights so downstream audit
/// rows can tell two extractor outputs apart.
fn fingerprint_weights(path: &std::path::Path) -> Result<String, ExtractorError> {
    let hash = std::fs::File::open(path)
        .and_then(fingerprint_reader)
        .map_err(|e| ExtractorError::ModelNotFound {
            id: format!("read {} failed: {e}", path.display()),
        })?;
    let bytes16: [u8; 16] = hash.as_bytes()[..16]
        .try_into()
        .expect("invariant: blake3 digest is 32 bytes, slicing the first 16 always succeeds");
    let mut hex = String::with_capacity(32);
    for b in &bytes16 {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok(hex)
}

const FINGERPRINT_READ_BUFFER_BYTES: usize = 64 * 1024;

fn fingerprint_reader(mut reader: impl std::io::Read) -> std::io::Result<blake3::Hash> {
    let mut hasher = blake3::Hasher::new();
    let mut buffer = [0; FINGERPRINT_READ_BUFFER_BYTES];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => return Ok(hasher.finalize()),
            Ok(read) => {
                hasher.update(&buffer[..read]);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Read, Write};

    #[test]
    fn fingerprint_empty_matches_golden() {
        let file = tempfile::NamedTempFile::new().unwrap();
        assert_eq!(
            fingerprint_weights(file.path()).unwrap(),
            "af1349b9f5f9a1a6a0404dea36dcc949"
        );
    }

    #[test]
    fn fingerprint_multibuffer_matches_whole_file() {
        let bytes: Vec<u8> = (0..FINGERPRINT_READ_BUFFER_BYTES * 3 + 17)
            .map(|i| (i % 251) as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        let expected = blake3::hash(&bytes).to_hex()[..32].to_owned();
        assert_eq!(fingerprint_weights(file.path()).unwrap(), expected);
    }

    struct InterruptedReader {
        inner: Cursor<Vec<u8>>,
        calls: usize,
        largest_request: usize,
    }

    impl Read for InterruptedReader {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            self.calls += 1;
            self.largest_request = self.largest_request.max(buffer.len());
            if self.calls == 2 {
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            let limit = buffer.len().min(17);
            self.inner.read(&mut buffer[..limit])
        }
    }

    #[test]
    fn fingerprint_reader_retries_interrupted_short_reads() {
        let bytes: Vec<u8> = (0..FINGERPRINT_READ_BUFFER_BYTES * 2 + 13)
            .map(|i| (i % 251) as u8)
            .collect();
        let expected = blake3::hash(&bytes);
        let mut reader = InterruptedReader {
            inner: Cursor::new(bytes),
            calls: 0,
            largest_request: 0,
        };
        assert_eq!(fingerprint_reader(&mut reader).unwrap(), expected);
        assert!(reader.calls > 2);
        assert_eq!(reader.largest_request, FINGERPRINT_READ_BUFFER_BYTES);
    }

    #[test]
    fn fingerprint_missing_weights_reports_path() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("missing-weights");
        let Err(ExtractorError::ModelNotFound { id }) = fingerprint_weights(&path) else {
            panic!("missing weights must report ModelNotFound");
        };
        assert!(id.starts_with(&format!("read {} failed:", path.display())));
    }

    #[test]
    fn fingerprint_read_failure_reports_path() {
        let directory = tempfile::tempdir().unwrap();
        let Err(ExtractorError::ModelNotFound { id }) = fingerprint_weights(directory.path())
        else {
            panic!("a directory cannot be read as weights");
        };
        assert!(id.starts_with(&format!("read {} failed:", directory.path().display())));
    }
}
