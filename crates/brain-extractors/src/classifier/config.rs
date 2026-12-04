//! Classifier model configuration.

use std::path::{Path, PathBuf};

use candle_core::{DType, Device};

use super::{
    DEFAULT_GLINER_THRESHOLD, DEFAULT_MAX_SEQ_LEN, NER_MODEL_DIR_NAME, NER_MODEL_REQUIRED_FILES,
};

// Runtime fingerprint of the verified packed Multi bundle installed by bootstrap-model.sh.
const BUNDLED_MODEL_FINGERPRINT: &str = "f7e810605dad8a27f316cfaa1c52d7fa";

#[derive(Debug, Clone)]
enum ModelSelection {
    Explicit,
    AutoDiscovered,
}

/// GLiNER2.5 classifier configuration.
#[derive(Debug, Clone)]
pub struct ClassifierConfig {
    /// Directory containing the model weights, tokenizer and encoder configuration.
    pub model_path: Option<PathBuf>,
    /// Inference device. Defaults to `Device::Cpu`.
    pub device: Device,
    /// Tensor dtype. Defaults to `DType::F32`.
    pub dtype: DType,
    /// Encoded tokens per inference window, including the label prompt. Default 384.
    pub max_seq_len: usize,
    /// Post-sigmoid acceptance threshold. Default 0.75.
    pub threshold: f32,
    selection: ModelSelection,
}

impl ClassifierConfig {
    /// Default config — model unloaded, CPU, F32.
    #[must_use]
    pub fn unloaded() -> Self {
        Self {
            model_path: None,
            device: Device::Cpu,
            dtype: DType::F32,
            max_seq_len: DEFAULT_MAX_SEQ_LEN,
            threshold: DEFAULT_GLINER_THRESHOLD,
            selection: ModelSelection::Explicit,
        }
    }

    /// Config pointing at an operator-provided model directory.
    #[must_use]
    pub fn with_model_path(path: PathBuf) -> Self {
        Self {
            model_path: Some(path),
            ..Self::unloaded()
        }
    }

    /// True when configuration selected a model directory.
    #[must_use]
    pub fn has_path(&self) -> bool {
        self.model_path.is_some()
    }

    /// Borrow the configured model directory. Use [`Self::has_path`]
    /// to gate; this returns an empty path when unset so error
    /// messages can still format it without a panic.
    #[must_use]
    pub fn model_path(&self) -> &std::path::Path {
        self.model_path
            .as_deref()
            .unwrap_or_else(|| std::path::Path::new(""))
    }

    /// The artifact fingerprint required by automatic discovery or the package path.
    #[must_use]
    pub fn expected_model_fingerprint(&self) -> Option<&'static str> {
        self.expected_model_fingerprint_at(&Path::new("/opt/brain/models").join(NER_MODEL_DIR_NAME))
    }

    fn expected_model_fingerprint_at(&self, packaged_path: &Path) -> Option<&'static str> {
        let selected_path = self.model_path.as_deref()?;
        let pinned = matches!(self.selection, ModelSelection::AutoDiscovered)
            || selected_path == packaged_path
            || matches!(
                (selected_path.canonicalize(), packaged_path.canonicalize()),
                (Ok(selected), Ok(packaged)) if selected == packaged
            );
        pinned.then_some(BUNDLED_MODEL_FINGERPRINT)
    }

    /// Discover a complete GLiNER2.5 bundle in [`default_xdg_model_dir`].
    /// Returns an [`unloaded`](Self::unloaded) config when an asset is missing.
    /// The server's `[extractors.classifier] model_path` takes precedence.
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
                model_path: Some(default_dir),
                selection: ModelSelection::AutoDiscovered,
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
    fn bundled_and_autodiscovered_paths_require_identity() {
        let package = Path::new("/opt/brain/models").join(NER_MODEL_DIR_NAME);
        let bundled = ClassifierConfig::with_model_path(package);
        assert_eq!(
            bundled.expected_model_fingerprint(),
            Some(BUNDLED_MODEL_FINGERPRINT)
        );

        let local = tempfile::tempdir().unwrap();
        let discovered = ClassifierConfig::auto_discover_with(
            &|key| (key == "XDG_DATA_HOME").then(|| local.path().display().to_string()),
            &|_| true,
        );
        assert_eq!(
            discovered.expected_model_fingerprint(),
            Some(BUNDLED_MODEL_FINGERPRINT)
        );

        let explicit = ClassifierConfig::with_model_path(discovered.model_path().to_owned());
        assert_eq!(explicit.expected_model_fingerprint(), None);
        assert_eq!(
            ClassifierConfig::unloaded().expected_model_fingerprint(),
            None
        );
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
