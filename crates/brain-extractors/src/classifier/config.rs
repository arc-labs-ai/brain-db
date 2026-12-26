//! Classifier model configuration.

use std::path::{Path, PathBuf};

use candle_core::{DType, Device};

use super::model::GroupedClassifyRequest;
use super::{
    DEFAULT_CLASSIFIER_THRESHOLD, DEFAULT_MAX_SEQ_LEN, NER_MODEL_DIR_NAME, NER_MODEL_REQUIRED_FILES,
};
use crate::framework::{assertion_stages::DetectInput, extractor::ExtractorError};

/// Acceptance settings for active-schema detection.
#[derive(Clone, Copy, Debug)]
pub struct ClassifierDetectionConfig {
    threshold: f32,
}

impl ClassifierDetectionConfig {
    pub fn new(threshold: f32) -> Result<Self, ExtractorError> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(ExtractorError::FeatureExtractionFailed {
                reason: "classifier acceptance threshold must be between zero and one".into(),
            });
        }
        Ok(Self { threshold })
    }

    pub const fn threshold(self) -> f32 {
        self.threshold
    }

    pub fn request(
        self,
        input: &DetectInput<'_>,
    ) -> Result<GroupedClassifyRequest, ExtractorError> {
        GroupedClassifyRequest::new(input, None)
    }
}

impl Default for ClassifierDetectionConfig {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_CLASSIFIER_THRESHOLD,
        }
    }
}

// Runtime fingerprint of the verified packed Multi bundle installed by bootstrap-model.sh.
const BUNDLED_MODEL_FINGERPRINT: &str = "f7e810605dad8a27f316cfaa1c52d7fa";

#[derive(Debug, Clone)]
enum ModelSource {
    Unset,
    Explicit(PathBuf),
    AutoDiscovered(PathBuf),
}

/// GLiNER2.5 classifier configuration.
#[derive(Debug, Clone)]
pub struct ClassifierConfig {
    model_source: ModelSource,
    /// Inference device. Defaults to `Device::Cpu`.
    pub device: Device,
    /// Tensor dtype. Defaults to `DType::F32`.
    pub dtype: DType,
    /// Encoded tokens per inference window, including the label prompt. Default 384.
    pub max_seq_len: usize,
    /// Post-sigmoid acceptance threshold. Default 0.75.
    pub threshold: f32,
}

impl ClassifierConfig {
    /// Default config — model unloaded, CPU, F32.
    #[must_use]
    pub fn unloaded() -> Self {
        Self {
            model_source: ModelSource::Unset,
            device: Device::Cpu,
            dtype: DType::F32,
            max_seq_len: DEFAULT_MAX_SEQ_LEN,
            threshold: DEFAULT_CLASSIFIER_THRESHOLD,
        }
    }

    /// Config pointing at an operator-provided model directory.
    #[must_use]
    pub fn with_model_path(path: PathBuf) -> Self {
        Self {
            model_source: ModelSource::Explicit(path),
            ..Self::unloaded()
        }
    }

    /// True when configuration selected a model directory.
    #[must_use]
    pub fn has_path(&self) -> bool {
        !matches!(self.model_source, ModelSource::Unset)
    }

    /// Borrow the configured model directory. Use [`Self::has_path`]
    /// to gate; this returns an empty path when unset so error
    /// messages can still format it without a panic.
    #[must_use]
    pub fn model_path(&self) -> &Path {
        match &self.model_source {
            ModelSource::Unset => Path::new(""),
            ModelSource::Explicit(path) | ModelSource::AutoDiscovered(path) => path.as_path(),
        }
    }

    /// The artifact fingerprint required by automatic discovery or the package path.
    #[must_use]
    pub fn expected_model_fingerprint(&self) -> Option<&'static str> {
        self.expected_model_fingerprint_at(&Path::new("/opt/brain/models").join(NER_MODEL_DIR_NAME))
    }

    fn expected_model_fingerprint_at(&self, packaged_path: &Path) -> Option<&'static str> {
        let selected_path = match &self.model_source {
            ModelSource::Unset => return None,
            ModelSource::Explicit(path) => path.as_path(),
            ModelSource::AutoDiscovered(_) => return Some(BUNDLED_MODEL_FINGERPRINT),
        };
        let pinned = selected_path == packaged_path
            || matches!(
                (selected_path.canonicalize(), packaged_path.canonicalize()),
                (Ok(selected), Ok(packaged)) if selected == packaged
            );
        pinned.then_some(BUNDLED_MODEL_FINGERPRINT)
    }

    /// Discover a complete GLiNER2.5 bundle in [`default_xdg_model_dir`].
    /// Returns an [`unloaded`](Self::unloaded) config when an asset is missing.
    #[must_use]
    pub fn auto_discover() -> Self {
        Self::auto_discover_with(&|k| std::env::var(k).ok(), &|p| p.is_file())
    }

    /// Closure-injection variant of [`Self::auto_discover`] for tests.
    /// `env` resolves the XDG / HOME directory base; `is_file` answers
    /// whether a candidate file exists on disk.
    #[must_use]
    pub fn auto_discover_with<E, F>(env: &E, is_file: &F) -> Self
    where
        E: Fn(&str) -> Option<String>,
        F: Fn(&Path) -> bool,
    {
        let Some(default_dir) = default_xdg_model_dir_with(env) else {
            return Self::unloaded();
        };
        if NER_MODEL_REQUIRED_FILES
            .iter()
            .all(|f| is_file(&default_dir.join(f)))
        {
            Self {
                model_source: ModelSource::AutoDiscovered(default_dir),
                ..Self::unloaded()
            }
        } else {
            Self::unloaded()
        }
    }
}

/// Compute the model directory under `$XDG_DATA_HOME/brain/models` or
/// `$HOME/.local/share/brain/models`. Returns `None` without either base path.
#[must_use]
pub fn default_xdg_model_dir() -> Option<PathBuf> {
    default_xdg_model_dir_with(&|k| std::env::var(k).ok())
}

/// Closure-injection variant of [`default_xdg_model_dir`].
#[must_use]
pub fn default_xdg_model_dir_with<E>(env: &E) -> Option<PathBuf>
where
    E: Fn(&str) -> Option<String>,
{
    if let Some(xdg) = env("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        return Some(
            PathBuf::from(xdg)
                .join("brain")
                .join("models")
                .join(NER_MODEL_DIR_NAME),
        );
    }
    let home = env("HOME").filter(|s| !s.is_empty())?;
    Some(
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("brain")
            .join("models")
            .join(NER_MODEL_DIR_NAME),
    )
}

impl Default for ClassifierConfig {
    fn default() -> Self {
        Self::unloaded()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_source_selects_directory_and_required_identity() {
        let unloaded = ClassifierConfig::unloaded();
        assert!(!unloaded.has_path());
        assert_eq!(unloaded.model_path(), Path::new(""));
        assert_eq!(unloaded.expected_model_fingerprint(), None);

        let package = Path::new("/opt/brain/models").join(NER_MODEL_DIR_NAME);
        let bundled = ClassifierConfig::with_model_path(package.clone());
        assert_eq!(bundled.model_path(), package.as_path());
        assert_eq!(
            bundled.expected_model_fingerprint(),
            Some(BUNDLED_MODEL_FINGERPRINT)
        );

        let local = tempfile::tempdir().unwrap();
        let external = local
            .path()
            .join("brain")
            .join("models")
            .join(NER_MODEL_DIR_NAME);
        let discovered = ClassifierConfig::auto_discover_with(
            &|key| (key == "XDG_DATA_HOME").then(|| local.path().display().to_string()),
            &|_| true,
        );
        assert!(discovered.has_path());
        assert_eq!(discovered.model_path(), external.as_path());
        assert_eq!(
            discovered.expected_model_fingerprint(),
            Some(BUNDLED_MODEL_FINGERPRINT)
        );

        let explicit = ClassifierConfig::with_model_path(external.clone());
        assert!(explicit.has_path());
        assert_eq!(explicit.model_path(), external.as_path());
        assert_eq!(explicit.expected_model_fingerprint(), None);
    }

    #[test]
    #[cfg(unix)]
    fn resolves_package_aliases_and_keeps_external_paths_unpinned() {
        let root = tempfile::tempdir().unwrap();
        let package = root.path().join("packaged");
        let operator = root.path().join("operator");
        let alias = root.path().join("alias");
        std::fs::create_dir(&package).unwrap();
        std::fs::create_dir(&operator).unwrap();
        std::os::unix::fs::symlink(&package, &alias).unwrap();

        for path in [alias, operator.join("..").join("packaged")] {
            assert_eq!(
                ClassifierConfig::with_model_path(path).expected_model_fingerprint_at(&package),
                Some(BUNDLED_MODEL_FINGERPRINT)
            );
        }
        assert_eq!(
            ClassifierConfig::with_model_path(operator).expected_model_fingerprint_at(&package),
            None
        );
    }
}
