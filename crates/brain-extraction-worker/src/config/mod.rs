use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};

use crate::model::ModelSelection;

pub struct Config {
    data_dir: PathBuf,
    model: ModelSelection,
    model_dir: PathBuf,
    idle_timeout: Duration,
    threads: usize,
    batch_max: usize,
    max_inflight_batches: usize,
    memory_limit_mb: usize,
}

impl Config {
    pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self> {
        let mut config = Self {
            data_dir: PathBuf::new(),
            model: ModelSelection::default(),
            model_dir: PathBuf::new(),
            idle_timeout: Duration::from_secs(300),
            threads: 0,
            batch_max: 16,
            max_inflight_batches: 2,
            memory_limit_mb: 0,
        };
        let mut model_dir = None;
        let mut shards = 0;
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            let flag = flag.to_str().context("worker flag is not UTF-8")?;
            let value = args
                .next()
                .with_context(|| format!("missing value for {flag}"))?;
            let number = || {
                value
                    .to_str()
                    .context("value is not UTF-8")?
                    .parse::<usize>()
                    .with_context(|| format!("invalid number for {flag}"))
            };
            match flag {
                "--data-dir" => config.data_dir = value.into(),
                "--model" => {
                    config.model =
                        ModelSelection::parse(value.to_str().context("model is not UTF-8")?)?;
                }
                "--model-dir" => model_dir = Some(value.into()),
                "--idle-timeout-sec" => config.idle_timeout = Duration::from_secs(number()? as u64),
                "--threads" => config.threads = number()?,
                "--shards" => shards = number()?,
                "--batch-max" => config.batch_max = number()?,
                "--max-inflight-batches" => config.max_inflight_batches = number()?,
                "--memory-limit-mb" => config.memory_limit_mb = number()?,
                _ => bail!("unknown worker flag"),
            }
        }
        if config.data_dir.as_os_str().is_empty() {
            bail!("--data-dir is required");
        }
        if config.memory_limit_mb == 0 {
            bail!("a positive --memory-limit-mb is required");
        }
        if config.idle_timeout.is_zero()
            || std::time::Instant::now()
                .checked_add(config.idle_timeout)
                .is_none()
            || config.batch_max == 0
            || !(1..=tokio::sync::Semaphore::MAX_PERMITS).contains(&config.max_inflight_batches)
        {
            bail!("worker limits must be positive and representable");
        }
        if config.threads == 0 {
            config.threads = std::thread::available_parallelism()?
                .get()
                .saturating_sub(shards)
                .max(1);
        }
        config.model_dir = model_dir
            .unwrap_or_else(|| PathBuf::from("/opt/brain/models").join(config.model.name()));
        Ok(config)
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn model(&self) -> &ModelSelection {
        &self.model
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn idle_timeout(&self) -> Duration {
        self.idle_timeout
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn batch_max(&self) -> usize {
        self.batch_max
    }

    pub fn max_inflight_batches(&self) -> usize {
        self.max_inflight_batches
    }

    pub fn memory_limit_mb(&self) -> usize {
        self.memory_limit_mb
    }
}
