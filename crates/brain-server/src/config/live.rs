//! The effective operator settings that can change while Brain is serving.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use brain_workers::{LiveWorkerIntervalPublisher, LiveWorkerIntervals, WorkerKind};
use parking_lot::RwLock;
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::bootstrap::logging::{LogFormat, LoggingHandle, LoggingUpdateError};

use super::{Config, WorkersConfig};

#[derive(Clone, Copy)]
enum LiveKey {
    LogFormat,
    LogLevel,
    CacheEviction,
}

impl LiveKey {
    const ALL: [Self; 3] = [Self::LogFormat, Self::LogLevel, Self::CacheEviction];

    fn find(path: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|key| key.path() == path)
    }

    const fn path(self) -> &'static str {
        match self {
            Self::LogFormat => "monitoring.logging.format",
            Self::LogLevel => "monitoring.logging.level",
            Self::CacheEviction => "workers.embedder_cache_eviction_interval_sec",
        }
    }

    fn changed(self, current: &EffectiveValues, next: &EffectiveValues) -> bool {
        match self {
            Self::LogFormat => current.format != next.format,
            Self::LogLevel => current.level != next.level,
            Self::CacheEviction => {
                current.intervals.embedder_cache_eviction()
                    != next.intervals.embedder_cache_eviction()
            }
        }
    }

    fn invalid(self) -> LiveConfigError {
        LiveConfigError::InvalidValue(self.path())
    }
}

/// Failure details safe to report through the admin listener.
#[derive(Debug, thiserror::Error)]
pub enum LiveConfigError {
    #[error("another live config edit is in progress")]
    Busy,
    #[error("the setting requires a restart")]
    RestartRequired,
    #[error("invalid value for {0}")]
    InvalidValue(&'static str),
    #[error("the configuration file could not be loaded")]
    InvalidFile,
    #[error("the logging subscriber could not be updated")]
    LoggingUnavailable(#[source] tracing_subscriber::reload::Error),
    #[error("the configuration differences could not be computed")]
    Serialization(#[from] serde_json::Error),
}

#[derive(Clone)]
struct EffectiveValues {
    level: String,
    format: LogFormat,
    intervals: LiveWorkerIntervals,
}

/// One controller for the process logging and shard worker cadences.
pub struct LiveConfig {
    path: PathBuf,
    logging: LoggingHandle,
    workers: LiveWorkerIntervalPublisher,
    admission: Arc<Semaphore>,
    effective: RwLock<EffectiveValues>,
}

impl LiveConfig {
    pub fn new(
        path: PathBuf,
        boot: &Config,
        logging: LoggingHandle,
    ) -> Result<Self, LiveConfigError> {
        let intervals = resolve_intervals(&boot.workers)?;
        let logs = logging.log_settings();
        let effective = EffectiveValues {
            level: logs.level().to_owned(),
            format: logs.format(),
            intervals,
        };
        Ok(Self {
            path,
            logging,
            workers: LiveWorkerIntervalPublisher::new(intervals),
            admission: Arc::new(Semaphore::new(1)),
            effective: RwLock::new(effective),
        })
    }

    #[must_use]
    pub fn worker_intervals(&self) -> LiveWorkerIntervalPublisher {
        self.workers.clone()
    }

    #[must_use]
    pub fn is_live_key(key: &str) -> bool {
        LiveKey::find(key).is_some()
    }

    /// Project a committed live snapshot over the loaded configuration.
    pub fn overlay(&self, config: &mut Config) {
        let values = self.effective.read().clone();
        config.monitoring.logging.level = values.level;
        config.monitoring.logging.format = values.format.as_str().to_owned();
        config.workers.embedder_cache_eviction_interval_sec =
            Some(values.intervals.embedder_cache_eviction().as_secs());
    }

    /// Reserve the only config edit slot before submitting blocking work.
    pub fn try_edit(self: &Arc<Self>) -> Result<LiveConfigEdit, LiveConfigError> {
        let permit = self
            .admission
            .clone()
            .try_acquire_owned()
            .map_err(|_| LiveConfigError::Busy)?;
        Ok(LiveConfigEdit {
            controller: self.clone(),
            _permit: permit,
        })
    }

    fn apply_logging(
        &self,
        level: Option<&str>,
        format: Option<LogFormat>,
    ) -> Result<(), LiveConfigError> {
        self.logging
            .apply_live(level, format)
            .map_err(|error| match error {
                LoggingUpdateError::InvalidLevel(_) => LiveKey::LogLevel.invalid(),
                LoggingUpdateError::SubscriberUnavailable(source) => {
                    LiveConfigError::LoggingUnavailable(source)
                }
            })
    }

    fn commit(&self, values: EffectiveValues) {
        self.workers.publish(values.intervals);
        *self.effective.write() = values;
    }
}

/// An admitted edit, held through validation and publication.
pub struct LiveConfigEdit {
    controller: Arc<LiveConfig>,
    _permit: OwnedSemaphorePermit,
}

impl LiveConfigEdit {
    pub fn set(self, path: &str, value: &str) -> Result<(), LiveConfigError> {
        let key = LiveKey::find(path).ok_or(LiveConfigError::RestartRequired)?;
        let mut next = self.controller.effective.read().clone();
        match key {
            LiveKey::LogLevel => {
                self.controller.apply_logging(Some(value), None)?;
                next.level = value.to_owned();
            }
            LiveKey::LogFormat => {
                next.format = value.parse().map_err(|_| key.invalid())?;
                self.controller.apply_logging(None, Some(next.format))?;
            }
            LiveKey::CacheEviction => {
                let interval = Duration::from_secs(value.parse().map_err(|_| key.invalid())?);
                next.intervals = LiveWorkerIntervals::new(interval).ok_or_else(|| key.invalid())?;
            }
        }
        self.controller.commit(next);
        Ok(())
    }

    /// Read the original file and reapply its live values.
    pub fn reload(self, boot: &Config) -> Result<ReloadReport, LiveConfigError> {
        let (requested, _) =
            Config::load(&self.controller.path).map_err(|_| LiveConfigError::InvalidFile)?;
        self.apply_reload(boot, requested)
    }

    fn apply_reload(
        self,
        boot: &Config,
        mut requested: Config,
    ) -> Result<ReloadReport, LiveConfigError> {
        let format = requested
            .monitoring
            .logging
            .format
            .parse()
            .map_err(|_| LiveKey::LogFormat.invalid())?;
        let next = EffectiveValues {
            level: requested.monitoring.logging.level.clone(),
            format,
            intervals: resolve_intervals(&requested.workers)?,
        };
        let current = self.controller.effective.read().clone();
        let reloaded = LiveKey::ALL
            .into_iter()
            .filter(|key| key.changed(&current, &next))
            .map(LiveKey::path)
            .collect();

        if requested.storage.shard_count.is_none() {
            requested.storage.shard_count = boot.storage.shard_count;
        }
        let boot_json = serde_json::to_value(boot)?;
        let requested_json = serde_json::to_value(&requested)?;
        let requires_restart = changed_paths(&boot_json, &requested_json)
            .into_iter()
            .filter(|path| !LiveConfig::is_live_key(path))
            .collect();

        self.controller
            .apply_logging(Some(&next.level), Some(next.format))?;
        self.controller.commit(next);
        Ok(ReloadReport {
            reloaded,
            requires_restart,
        })
    }
}

/// Key paths affected or pending restart after a reload.
pub struct ReloadReport {
    reloaded: Vec<&'static str>,
    requires_restart: Vec<String>,
}

impl ReloadReport {
    #[must_use]
    pub fn reloaded(&self) -> &[&'static str] {
        &self.reloaded
    }

    #[must_use]
    pub fn requires_restart(&self) -> &[String] {
        &self.requires_restart
    }

    #[must_use]
    pub fn is_unchanged(&self) -> bool {
        self.reloaded.is_empty() && self.requires_restart.is_empty()
    }
}

fn resolve_intervals(config: &WorkersConfig) -> Result<LiveWorkerIntervals, LiveConfigError> {
    let workers = config.maintenance_worker_configs();
    let interval = |kind| {
        workers
            .iter()
            .find(|(worker, _)| *worker == kind)
            .expect("live worker must have a maintenance cadence")
            .1
            .interval
    };
    LiveWorkerIntervals::new(interval(WorkerKind::EmbedderCacheEvict))
        .ok_or_else(|| LiveKey::CacheEviction.invalid())
}

/// Collect sorted dotted paths for all changed leaves.
fn changed_paths(old: &Value, new: &Value) -> Vec<String> {
    let mut out = Vec::new();
    diff_into(old, new, "", &mut out);
    out.sort();
    out
}

fn diff_into(old: &Value, new: &Value, prefix: &str, out: &mut Vec<String>) {
    match (old, new) {
        (Value::Object(old), Value::Object(new)) => {
            let keys: BTreeSet<_> = old.keys().chain(new.keys()).collect();
            for key in keys {
                let path = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                match (old.get(key), new.get(key)) {
                    (Some(before), Some(after)) => diff_into(before, after, &path, out),
                    _ => out.push(path),
                }
            }
        }
        _ => {
            if old != new {
                out.push(prefix.to_owned());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bootstrap::logging::isolated_for_test;

    #[test]
    fn memories_list_rejects_zero_visit_budget() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/docker.toml");
        let key = "BRAIN__MEMORY__LIST_VISIT_BUDGET";
        let zero = [(key.into(), "0".into())].into();
        let error = Config::load_with_env(&path, &zero).unwrap_err().to_string();
        assert!(
            error.contains("memory.list_visit_budget must be a positive integer"),
            "{error}"
        );

        let (boot, _) = Config::load_with_env(&path, &Default::default()).unwrap();
        assert_eq!(boot.memory.list_visit_budget().get(), 4_096);
        let positive = [(key.into(), "17".into())].into();
        let (requested, _) = Config::load_with_env(&path, &positive).unwrap();
        assert_eq!(requested.memory.list_visit_budget().get(), 17);

        let (_subscriber, logging) = isolated_for_test();
        logging.reconfigure(&boot.monitoring.logging);
        let live = Arc::new(LiveConfig::new(path, &boot, logging).unwrap());
        let report = live
            .try_edit()
            .unwrap()
            .apply_reload(&boot, requested)
            .unwrap();
        assert!(report.reloaded().is_empty());
        assert_eq!(report.requires_restart(), &["memory.list_visit_budget"]);
    }

    #[test]
    fn memories_forget_grace_config_resolves_once() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/docker.toml");
        let (boot, _) = Config::load_with_env(&path, &Default::default()).unwrap();
        assert_eq!(
            boot.memory.forget_grace().duration(),
            Duration::from_secs(604_800)
        );

        let env = [("BRAIN__MEMORY__FORGET_GRACE".into(), "18446744073".into())].into();
        let (requested, _) = Config::load_with_env(&path, &env).unwrap();
        assert_eq!(
            requested.memory.forget_grace().as_nanos(),
            18_446_744_073_000_000_000
        );

        let (_subscriber, logging) = isolated_for_test();
        logging.reconfigure(&boot.monitoring.logging);
        let live = Arc::new(LiveConfig::new(path, &boot, logging).unwrap());
        let report = live
            .try_edit()
            .unwrap()
            .apply_reload(&boot, requested)
            .unwrap();
        assert!(report.reloaded().is_empty());
        assert_eq!(report.requires_restart(), &["memory.forget_grace"]);
        let mut effective = boot.clone();
        live.overlay(&mut effective);
        assert_eq!(effective.memory, boot.memory);
    }

    #[test]
    fn memories_history_policy() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/docker.toml");
        let (boot, _) = Config::load_with_env(&path, &Default::default()).unwrap();
        let memory = serde_json::to_value(&boot.memory).unwrap();
        assert_eq!(memory["max_entries_per_memory"], 5_000);
        assert_eq!(memory["max_age"], 2_592_000);

        for (key, path_suffix, value, message) in [
            (
                "MAX_ENTRIES_PER_MEMORY",
                "max_entries_per_memory",
                "0",
                "must be",
            ),
            (
                "MAX_ENTRIES_PER_MEMORY",
                "max_entries_per_memory",
                "4294967296",
                "must be",
            ),
            ("MAX_AGE", "max_age", "0", "positive integer"),
            ("MAX_AGE", "max_age", "invalid", "positive integer"),
            ("MAX_AGE", "max_age", "18446744074", "nanosecond range"),
        ] {
            let env = [(format!("BRAIN__MEMORY__{key}"), value.into())].into();
            let error = Config::load_with_env(&path, &env).unwrap_err().to_string();
            assert!(error.contains(&format!("memory.{path_suffix}")), "{error}");
            assert!(error.contains(message), "{error}");
        }

        let env = [
            ("BRAIN__MEMORY__MAX_ENTRIES_PER_MEMORY".into(), "1".into()),
            ("BRAIN__MEMORY__MAX_AGE".into(), "18446744073".into()),
        ]
        .into();
        let (requested, _) = Config::load_with_env(&path, &env).unwrap();
        let memory = serde_json::to_value(&requested.memory).unwrap();
        assert_eq!(memory["max_entries_per_memory"], 1);
        assert_eq!(memory["max_age"], 18_446_744_073_u64);

        let (_subscriber, logging) = isolated_for_test();
        logging.reconfigure(&boot.monitoring.logging);
        let live = Arc::new(LiveConfig::new(path, &boot, logging).unwrap());
        let report = live
            .try_edit()
            .unwrap()
            .apply_reload(&boot, requested)
            .unwrap();
        assert!(report.reloaded().is_empty());
        assert_eq!(
            report.requires_restart(),
            &["memory.max_age", "memory.max_entries_per_memory"]
        );
        let mut effective = boot.clone();
        live.overlay(&mut effective);
        assert_eq!(effective.memory, boot.memory);
    }

    #[test]
    fn direct_set_updates_only_the_named_key() {
        let (_subscriber, logging) = isolated_for_test();
        let boot = Config::for_tests();
        let live = Arc::new(LiveConfig::new(PathBuf::new(), &boot, logging.clone()).unwrap());
        let worker_intervals = live.worker_intervals();
        live.try_edit()
            .unwrap()
            .set(LiveKey::CacheEviction.path(), "9")
            .unwrap();
        assert_eq!(
            worker_intervals.current().embedder_cache_eviction(),
            Duration::from_secs(9)
        );
        assert_eq!(
            logging.log_settings().level(),
            boot.monitoring.logging.level
        );
        assert_eq!(logging.log_settings().format(), LogFormat::Compact);

        for (key, value) in [
            (LiveKey::LogFormat, "json"),
            (LiveKey::LogLevel, "trace"),
            (LiveKey::CacheEviction, "17"),
        ] {
            live.try_edit().unwrap().set(key.path(), value).unwrap();
        }
        let mut effective = boot.clone();
        live.overlay(&mut effective);
        assert_eq!(effective.monitoring.logging.level, "trace");
        assert_eq!(effective.monitoring.logging.format, "json");
        assert_eq!(
            effective.monitoring.logging.output,
            boot.monitoring.logging.output
        );
        assert_eq!(
            effective.workers.embedder_cache_eviction_interval_sec,
            Some(17)
        );
        assert_eq!(logging.log_settings().format(), LogFormat::Json);
        assert_eq!(
            worker_intervals.current().embedder_cache_eviction(),
            Duration::from_secs(17)
        );

        assert!(matches!(
            live.try_edit()
                .unwrap()
                .set("monitoring.logging.output", "stderr"),
            Err(LiveConfigError::RestartRequired)
        ));
    }

    #[test]
    fn reload_reverts_runtime_values_and_reports_boot_fixed_changes() {
        let (_subscriber, logging) = isolated_for_test();
        let mut boot = Config::for_tests();
        boot.storage.shard_count = Some(4);
        let live = Arc::new(LiveConfig::new(PathBuf::new(), &boot, logging.clone()).unwrap());
        let defaults = live.worker_intervals().current();
        for (key, value) in [
            (LiveKey::LogFormat, "json"),
            (LiveKey::LogLevel, "trace"),
            (LiveKey::CacheEviction, "17"),
        ] {
            live.try_edit().unwrap().set(key.path(), value).unwrap();
        }

        let mut file = boot.clone();
        file.storage.shard_count = None;
        file.hnsw.ef_search += 1;
        file.admin.token = Some("rotated-test-admin-token".to_owned());
        let report = live.try_edit().unwrap().apply_reload(&boot, file).unwrap();
        assert_eq!(report.reloaded(), &LiveKey::ALL.map(LiveKey::path));
        assert_eq!(
            report.requires_restart(),
            &["admin.token", "hnsw.ef_search"]
        );
        assert!(!report.is_unchanged());
        assert_eq!(live.worker_intervals().current(), defaults);
        assert_eq!(logging.log_settings().format(), LogFormat::Compact);
        assert_eq!(logging.log_settings().level(), "info");

        let mut effective = boot.clone();
        live.overlay(&mut effective);
        assert_eq!(effective.storage.shard_count, Some(4));
        assert_eq!(effective.hnsw.ef_search, boot.hnsw.ef_search);
        assert_eq!(effective.admin.token, boot.admin.token);
        assert_eq!(effective.monitoring.logging, boot.monitoring.logging);
        assert!(live
            .try_edit()
            .unwrap()
            .apply_reload(&boot, boot.clone())
            .unwrap()
            .is_unchanged());
    }

    #[test]
    fn invalid_settings_publish_nothing_and_do_not_expose_input() {
        let (_subscriber, logging) = isolated_for_test();
        let boot = Config::for_tests();
        let live = Arc::new(LiveConfig::new(PathBuf::new(), &boot, logging.clone()).unwrap());
        let initial = live.worker_intervals().current();
        for (key, raw) in [
            (LiveKey::LogLevel, "private-input=["),
            (LiveKey::LogFormat, "private-format"),
            (LiveKey::CacheEviction, "0"),
            (LiveKey::CacheEviction, "18446744073709551615"),
        ] {
            let error = live.try_edit().unwrap().set(key.path(), raw).unwrap_err();
            assert!(matches!(&error, LiveConfigError::InvalidValue(path) if *path == key.path()));
            assert!(!error.to_string().contains(raw));
        }

        let mut requested = boot.clone();
        requested.workers.embedder_cache_eviction_interval_sec = Some(9);
        requested.monitoring.logging.format = "json".to_owned();
        requested.monitoring.logging.level = "secret-invalid-level=[".to_owned();
        assert!(matches!(
            live.try_edit().unwrap().apply_reload(&boot, requested),
            Err(LiveConfigError::InvalidValue("monitoring.logging.level"))
        ));
        assert_eq!(live.worker_intervals().current(), initial);
        assert_eq!(logging.log_settings().format(), LogFormat::Compact);
        assert_eq!(logging.log_settings().level(), "info");
        let mut effective = boot.clone();
        live.overlay(&mut effective);
        assert_eq!(effective.monitoring.logging, boot.monitoring.logging);
    }

    #[test]
    fn active_edit_refuses_another_editor_without_blocking_reads() {
        let (_subscriber, logging) = isolated_for_test();
        let boot = Config::for_tests();
        let live = Arc::new(LiveConfig::new(PathBuf::new(), &boot, logging).unwrap());
        let edit = live.try_edit().unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(matches!(live.try_edit(), Err(LiveConfigError::Busy)));
                let mut effective = boot.clone();
                live.overlay(&mut effective);
                assert_eq!(effective.monitoring.logging, boot.monitoring.logging);
            });
        });
        assert!(matches!(
            edit.reload(&boot),
            Err(LiveConfigError::InvalidFile)
        ));
        assert!(live.try_edit().is_ok());
    }
}
