use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{bail, Context, Result};

use crate::model::ModelSelection;

#[derive(Clone, Copy)]
pub enum Weights {
    Q8,
    F16,
}

pub struct Config {
    pub data_dir: PathBuf,
    pub model: ModelSelection,
    pub model_dir: PathBuf,
    pub weights: Weights,
    pub idle_timeout: Duration,
    pub threads: usize,
    pub batch_max: usize,
    pub max_inflight_batches: usize,
    pub memory_limit_mb: usize,
}

impl Config {
    pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self> {
        let mut config = Self {
            data_dir: PathBuf::new(),
            model: ModelSelection::default(),
            model_dir: PathBuf::new(),
            weights: Weights::Q8,
            idle_timeout: Duration::from_secs(300),
            threads: 0,
            batch_max: 16,
            max_inflight_batches: 2,
            memory_limit_mb: 512,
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
                "--weights" => {
                    config.weights = match value.to_str() {
                        Some("q8_0") => Weights::Q8,
                        Some("f16") => Weights::F16,
                        _ => bail!("weights must be q8_0 or f16"),
                    }
                }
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
        if config.idle_timeout.is_zero()
            || std::time::Instant::now()
                .checked_add(config.idle_timeout)
                .is_none()
            || config.batch_max == 0
            || !(1..=tokio::sync::Semaphore::MAX_PERMITS).contains(&config.max_inflight_batches)
            || config.memory_limit_mb == 0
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
}
